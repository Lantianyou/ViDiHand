#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Phase 1 training: train SomaParamHead directly through differentiable SOMAHandLayer FK on cached ViDiHand2 features.

Example:
    CUDA_VISIBLE_DEVICES=0 python train/train_phase1_soma_head.py \
        --cache-dir /data/shared/datasets/egohandbench_phase1_cache \
        --datasets h2o arctic \
        --out-dir runs/phase1_soma_head \
        --epochs 60
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.io import tf32
from utils.mano import ManoModel
from utils.soma_hand import SomaHandModel
from vidihand_v2.archs.soma_heads import SomaParamHead

# MANO-21 parent list for bone-vector supervision (20 bones).
BONE_CHILDREN = tuple(range(1, 21))
BONE_PARENTS = tuple(ManoModel.parents[1:21])
FINGERTIP_IDX = (16, 17, 18, 19, 20)


def procrustes_align(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Rigid similarity alignment (scale + rotation + translation) of `pred [N, J, 3]` onto `target [N, J, 3]`."""
    mu_p = pred.mean(axis=1, keepdims=True)
    mu_t = target.mean(axis=1, keepdims=True)
    p0 = pred - mu_p
    t0 = target - mu_t
    var_p = (p0 ** 2).sum(axis=(1, 2), keepdims=True).clip(min=1e-12)
    h = np.einsum("nji,njk->nik", p0, t0)
    u, s, vt = np.linalg.svd(h)
    v = np.swapaxes(vt, -1, -2)
    ut = np.swapaxes(u, -1, -2)
    det = np.linalg.det(v @ ut)
    sign = np.ones((len(pred), 3), dtype=np.float64)
    sign[:, 2] = np.where(det < 0, -1.0, 1.0)
    r = (v * sign[:, None, :]) @ ut
    scale = (s * sign).sum(axis=-1)[:, None, None] / var_p
    return scale * np.einsum("njk,nik->nji", p0, r) + mu_t


def load_cache_split(cache_dir: Path, datasets: list[str], split: str) -> list[dict]:
    clips = []
    for ds in datasets:
        split_dir = cache_dir / ds / split
        if not split_dir.exists():
            continue
        for pt in sorted(split_dir.glob("*.pt")):
            d = torch.load(pt, map_location="cpu", weights_only=False)
            if d["gt_valid"].any():
                clips.append(d)
    return clips


def compute_loss(pred_rel, pred_dict, gt_rel, valid, bone_c, bone_p, joint_weights, args):
    """Differentiable wrist-relative joint + bone + PCA/residual/identity prior + temporal smoothness loss."""
    # pred_rel, gt_rel: [T, 2, 21, 3] in metres; valid: [T, 2] bool
    mask = valid.unsqueeze(-1).unsqueeze(-1).float()  # [T, 2, 1, 1]
    denom = mask.sum().clamp_min(1.0)

    diff_mm = (pred_rel - gt_rel) * 1000.0  # mm
    per_joint_err = F.smooth_l1_loss(pred_rel * 1000.0, gt_rel * 1000.0, beta=5.0, reduction="none")
    per_joint_err = (per_joint_err * joint_weights).sum(dim=(-1, -2)) / joint_weights.sum()
    joint_loss = (per_joint_err * valid.float()).sum() / denom

    # Bone vectors (directions + lengths)
    pred_bones = (pred_rel[:, :, bone_c] - pred_rel[:, :, bone_p]) * 1000.0
    gt_bones = (gt_rel[:, :, bone_c] - gt_rel[:, :, bone_p]) * 1000.0
    bone_err = (pred_bones - gt_bones).abs().mean(dim=(-1, -2))
    bone_loss = (bone_err * valid.float()).sum() / denom

    # Priors keep articulation inside natural SOMA manifold & avoid metacarpal drift
    pca_reg = (pred_dict["pca_pose"].square().mean(dim=-1) * valid.float()).sum() / denom
    res_reg = (pred_dict["res_expmap"].square().mean(dim=(-1, -2)) * valid.float()).sum() / denom
    id_reg = pred_dict["identity"].square().mean()

    # Temporal velocity smoothness on consecutive valid frames
    if pred_rel.shape[0] > 1:
        v_mask = (valid[1:] & valid[:-1]).float()
        v_denom = v_mask.sum().clamp_min(1.0)
        pred_vel = (pred_rel[1:] - pred_rel[:-1]) * 1000.0
        gt_vel = (gt_rel[1:] - gt_rel[:-1]) * 1000.0
        vel_loss = ((pred_vel - gt_vel).abs().mean(dim=(-1, -2)) * v_mask).sum() / v_denom
    else:
        vel_loss = pred_rel.new_zeros(())

    total = (
        joint_loss
        + args.w_bone * bone_loss
        + args.w_vel * vel_loss
        + args.w_pca * pca_reg
        + args.w_res * res_reg
        + args.w_id * id_reg
    )
    stats = dict(
        loss=float(total.item()),
        joint=float(joint_loss.item()),
        bone=float(bone_loss.item()),
        vel=float(vel_loss.item()),
        pca=float(pca_reg.item()),
        res=float(res_reg.item()),
    )
    return total, stats


@torch.no_grad()
@tf32(False)
def evaluate(head: SomaParamHead, soma_model: SomaHandModel, clips: list[dict], device: torch.device) -> dict:
    head.eval()
    soma_w_errs, soma_pa_errs = [], []
    mano_w_errs, mano_pa_errs = [], []
    for clip in clips:
        hf = clip["hand_feat"].to(device)
        st = clip["shape_tokens"].to(device)
        ex = clip["exists_3d"].to(device)
        gt = clip["gt_joints21"].numpy()
        valid = clip["gt_valid"].numpy()
        gt_rel = gt - gt[:, :, :1]

        pred = head(hf, st, ex)
        rel, _ = head.forward_kinematics(soma_model, pred, subset="21")
        rel_np = rel.cpu().numpy()

        p_valid = rel_np[valid].astype(np.float64)
        g_valid = gt_rel[valid].astype(np.float64)
        if len(p_valid) == 0:
            continue
        soma_w_errs.append(np.linalg.norm(p_valid - g_valid, axis=-1) * 1000.0)
        soma_pa_errs.append(np.linalg.norm(procrustes_align(p_valid, g_valid) - g_valid, axis=-1) * 1000.0)

        if "mano_rel21" in clip:
            m_valid = clip["mano_rel21"].numpy()[valid].astype(np.float64)
            mano_w_errs.append(np.linalg.norm(m_valid - g_valid, axis=-1) * 1000.0)
            mano_pa_errs.append(np.linalg.norm(procrustes_align(m_valid, g_valid) - g_valid, axis=-1) * 1000.0)

    out = dict(
        soma_w_mpjpe_mm=float(np.concatenate(soma_w_errs).mean()) if soma_w_errs else float("nan"),
        soma_pa_mpjpe_mm=float(np.concatenate(soma_pa_errs).mean()) if soma_pa_errs else float("nan"),
        num_hands=int(sum(len(x) for x in soma_w_errs)),
    )
    if mano_w_errs:
        out["mano_baseline_w_mpjpe_mm"] = float(np.concatenate(mano_w_errs).mean())
        out["mano_baseline_pa_mpjpe_mm"] = float(np.concatenate(mano_pa_errs).mean())
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", default=["h2o", "arctic"])
    parser.add_argument("--out-dir", type=Path, default=Path("runs/phase1_soma_head"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--clips-per-step", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--w-bone", type=float, default=1.0)
    parser.add_argument("--w-vel", type=float, default=0.5)
    parser.add_argument("--w-pca", type=float, default=0.05)
    parser.add_argument("--w-res", type=float, default=2.0)
    parser.add_argument("--w-id", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_clips = load_cache_split(args.cache_dir, args.datasets, "train")
    test_clips = load_cache_split(args.cache_dir, args.datasets, "test")
    print(f"Loaded {len(train_clips)} train clips, {len(test_clips)} test clips from {args.datasets}", flush=True)
    if not train_clips:
        raise RuntimeError(f"No cached train clips found in {args.cache_dir}")

    # Dense PyTorch skinning keeps autograd fast and deterministic for FK-only training.
    soma_model = SomaHandModel(device=device, lod="low", mode="torch", apply_correctives=False)
    head = SomaParamHead(hidden=train_clips[0]["hand_feat"].shape[-1]).to(device)
    num_params = sum(p.numel() for p in head.parameters() if p.requires_grad)
    print(f"SomaParamHead trainable params: {num_params / 1e6:.2f}M", flush=True)

    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(train_clips) / args.clips_per_step))
    total_steps = args.epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.lr * 0.02)

    bone_c = torch.as_tensor(BONE_CHILDREN, dtype=torch.long, device=device)
    bone_p = torch.as_tensor(BONE_PARENTS, dtype=torch.long, device=device)
    jw = torch.ones(21, 1, device=device)
    jw[list(FINGERTIP_IDX)] = 1.5
    joint_weights = jw.view(1, 1, 21, 1)

    best_pa = float("inf")
    history = []
    t_start = time.time()

    with tf32(False):
        for epoch in range(1, args.epochs + 1):
            head.train()
            order = list(range(len(train_clips)))
            random.shuffle(order)
            ep_stats = []
            for start in range(0, len(order), args.clips_per_step):
                batch_ids = order[start : start + args.clips_per_step]
                optimizer.zero_grad(set_to_none=True)
                batch_loss = 0.0
                for idx in batch_ids:
                    clip = train_clips[idx]
                    t_len = clip["hand_feat"].shape[0]
                    if t_len > args.window:
                        s0 = random.randint(0, t_len - args.window)
                        sl = slice(s0, s0 + args.window)
                    else:
                        sl = slice(0, t_len)
                    valid = clip["gt_valid"][sl].to(device)
                    if not valid.any():
                        continue
                    hf = clip["hand_feat"][sl].to(device)
                    st = clip["shape_tokens"][sl].to(device)
                    ex = clip["exists_3d"][sl].to(device)
                    gt = clip["gt_joints21"][sl].to(device)
                    gt_rel = torch.nan_to_num(gt - gt[:, :, :1], nan=0.0)

                    pred = head(hf, st, ex)
                    pred_rel, _ = head.forward_kinematics(soma_model, pred, subset="21")
                    loss, st_dict = compute_loss(pred_rel, pred, gt_rel, valid, bone_c, bone_p, joint_weights, args)
                    (loss / len(batch_ids)).backward()
                    batch_loss += loss.item()
                    ep_stats.append(st_dict)

                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                optimizer.step()
                scheduler.step()

            if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
                metrics = evaluate(head, soma_model, test_clips, device) if test_clips else {}
                mean_loss = float(np.mean([s["loss"] for s in ep_stats])) if ep_stats else 0.0
                mean_j = float(np.mean([s["joint"] for s in ep_stats])) if ep_stats else 0.0
                elapsed = time.time() - t_start
                msg = (
                    f"[epoch {epoch:03d}/{args.epochs} | {elapsed:5.1f}s | lr={scheduler.get_last_lr()[0]:.2e}] "
                    f"train_loss={mean_loss:.2f} (j={mean_j:.2f}mm)"
                )
                if metrics:
                    msg += (
                        f" | test SOMA W-MPJPE={metrics['soma_w_mpjpe_mm']:.2f}mm "
                        f"PA-MPJPE={metrics['soma_pa_mpjpe_mm']:.2f}mm"
                    )
                    if "mano_baseline_pa_mpjpe_mm" in metrics:
                        msg += (
                            f" (MANO baseline: W={metrics['mano_baseline_w_mpjpe_mm']:.2f}mm "
                            f"PA={metrics['mano_baseline_pa_mpjpe_mm']:.2f}mm)"
                        )
                    if metrics["soma_pa_mpjpe_mm"] < best_pa:
                        best_pa = metrics["soma_pa_mpjpe_mm"]
                        save_file({k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}, str(args.out_dir / "soma_head_best.safetensors"))
                print(msg, flush=True)
                history.append(dict(epoch=epoch, train_loss=mean_loss, train_joint_mm=mean_j, **metrics))

    save_file({k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}, str(args.out_dir / "soma_head_last.safetensors"))
    (args.out_dir / "metrics.json").write_text(json.dumps(dict(best_pa_mpjpe_mm=best_pa, history=history), indent=2))
    print(f"Done! Best test PA-MPJPE={best_pa:.2f} mm -> {args.out_dir / 'soma_head_best.safetensors'}", flush=True)


if __name__ == "__main__":
    main()
