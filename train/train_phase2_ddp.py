#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Phase 2 8-GPU DDP joint fine-tuning: Tower LoRA + Projector + SomaParamHead through differentiable SOMAHandLayer FK.

Supports:
  - Stage 2a (default): 21-latent (81-frame) video chunks with gradient checkpointing.
  - Stage 2b (`--ar-rollout`): 2-window causal KV-cache rollout fine-tuning (unfreezes `gate_video`/`gate_token`).

Launch on 8x RTX 4090 48GB (`gpu-130`):
    torchrun --nproc_per_node=8 --master_port=29910 train/train_phase2_ddp.py \
        --latent-dir /data/shared/datasets/egohandbench_phase2_latents \
        --datasets h2o arctic hot3d \
        --init-soma-head runs/phase1_soma_head/soma_head_best.safetensors \
        --out-dir runs/phase2_lora_soma \
        --steps 6000
"""

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import yaml
from safetensors.torch import load_file, save_file
from torch.nn.parallel import DistributedDataParallel as DDP

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from train.train_phase1_soma_head import BONE_CHILDREN, BONE_PARENTS, FINGERTIP_IDX, procrustes_align
from utils.io import checkpoint, tf32
from utils.mano import ManoModel
from utils.soma_hand import SomaHandModel
from vidihand_v2.archs.soma_heads import SomaParamHead
from vidihand_v2.archs.vidihand2_arch import Projector, Tower

OPENPOSE_ORDER = tuple(ManoModel.openpose)


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_dist() else 0


def get_world() -> int:
    return dist.get_world_size() if is_dist() else 1


class Phase2Model(nn.Module):
    """Jointly trainable Tower (frozen Wan2.2 base + trainable LoRA/adapters) + Projector + SomaParamHead."""

    def __init__(self, cfg: dict, device: torch.device, ar_rollout: bool = False):
        super().__init__()
        dit, vae, tok = cfg["dit"], cfg["vae"], cfg["tokens"]
        pc, hidden, th = cfg["projector"], cfg["projector"]["hidden"], cfg["time_decoder"]["hidden"]

        vdm = load_file(str(checkpoint("vidihand_v2/vdm.safetensors")))
        part = lambda state, prefix: {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        with torch.device("meta"):
            self.tower = Tower(**dit, z_dim=vae["z_dim"], hidden=hidden, n_tokens=sum(tok.values()))
        self.tower.load_state_dict(part(vdm, "tower."), strict=True, assign=True)
        # Keep frozen 2.6B Wan2.2 base weights in bfloat16 (~5.2 GB VRAM), adapters in float32.
        self.tower = self.tower.to(device=device, dtype=torch.bfloat16)
        self.tower.grad_checkpoint = True
        with torch.no_grad(), tf32(True):
            self.tower.prepare(vdm["prompt_embedding"].to(device))

        heads = load_file(str(checkpoint("vidihand_v2/projector.safetensors")))
        self.projector = Projector(dit["dim"], **pc, **{f"n_{k}": v for k, v in tok.items()}, time_hidden=th)
        self.projector.load_state_dict(part(heads, "projector."), strict=True)
        self.projector = self.projector.to(device=device, dtype=torch.float32)

        self.soma_head = SomaParamHead(hidden=hidden).to(device=device, dtype=torch.float32)
        self._configure_trainable(ar_rollout=ar_rollout)

    def _configure_trainable(self, ar_rollout: bool):
        # 1. Freeze all of Tower first, then unfreeze LoRA + adapter layers in float32.
        for p in self.tower.parameters():
            p.requires_grad_(False)
        for name, p in self.tower.named_parameters():
            is_adapter = (
                "lora_a" in name
                or "lora_b" in name
                or name.startswith("patch_lora.")
                or name.startswith("task_up.")
                or name.startswith("task_down.")
                or (ar_rollout and (name == "gate_video" or name == "gate_token"))
            )
            if is_adapter:
                p.data = p.data.float()
                p.requires_grad_(True)

        # 2. Freeze Projector's unused legacy MANO regression heads so DDP has zero unused params.
        for name, p in self.projector.named_parameters():
            unused = (
                name.startswith("head_global_orient.")
                or name.startswith("head_hand_pose.")
                or name.startswith("head_betas_hand.")
            )
            p.requires_grad_(not unused)

        # 3. Unfreeze all of SomaParamHead.
        for p in self.soma_head.parameters():
            p.requires_grad_(True)

    def load_phase2_weights(self, soma_head_path=None, tower_lora_path=None, projector_path=None):
        if tower_lora_path is not None:
            sd = load_file(str(tower_lora_path))
            _, unexpected = self.tower.load_state_dict(sd, strict=False)
            if unexpected:
                raise RuntimeError(f"Unexpected keys in tower_lora: {unexpected[:5]}")
        if projector_path is not None:
            self.projector.load_state_dict(load_file(str(projector_path)), strict=True)
        if soma_head_path is not None:
            self.soma_head.load_state_dict(load_file(str(soma_head_path)), strict=True)

    def tower_adapter_state_dict(self) -> dict[str, torch.Tensor]:
        return {
            name: p.detach().cpu().contiguous()
            for name, p in self.tower.named_parameters()
            if (
                "lora_a" in name
                or "lora_b" in name
                or name.startswith("patch_lora.")
                or name.startswith("task_up.")
                or name.startswith("task_down.")
                or name in ("gate_video", "gate_token")
            )
        }

    def forward(
        self,
        latent_win: torch.Tensor,
        lead: int,
        n_frames: int,
        intr_lat: list[tuple[float, float, float, float]],
        canvas: tuple[int, int],
        cache=None,
        capture: bool = False,
    ):
        return self.forward_chunk(latent_win, lead, n_frames, intr_lat, canvas, cache=cache, capture=capture)

    def forward_chunk(
        self,
        latent_win: torch.Tensor,
        lead: int,
        n_frames: int,
        intr_lat: list[tuple[float, float, float, float]],
        canvas: tuple[int, int],
        cache=None,
        capture: bool = False,
    ):
        """Run Tower -> Projector -> SomaParamHead on one causal latent window."""
        (feat, special), _, caps = self.tower(
            latent_win, self.projector.seeds(latent_win.shape[2]), cache, capture, fork=False
        )
        f, h, w = feat.shape[2:]
        x = self.projector.grid(feat, intr_lat, canvas)
        s, hand = self.projector.hands(special, x, n_frames, lead, h, w)

        jt = s[:, :, self.projector.n_hand : self.projector.n_hand + self.projector.n_joint].reshape(f, self.projector.n_joint, self.projector.hidden)
        kv = self.projector.readout_kvnorm(x)
        jf, attn = self.projector.readout_attn(self.projector.readout_qnorm(jt), kv, kv, need_weights=True, average_attn_weights=True)
        mu, m2 = self.projector.soft_moments(attn, h, w)
        rootrel = self.projector.head_joint_3d(jf).reshape(1, f, 2, 21, 3)
        rootrel = rootrel - rootrel[:, :, :, 0:1, :]
        from vidihand_v2.archs.vidihand2_arch import coord_frames

        j2d, _ = coord_frames(self.projector.time["coord"], mu.reshape(1, f, 2, 21, 2), rootrel, m2.reshape(1, f, 2, 21, 2), n_frames, lead)
        exists_2d_logits = self.projector.head_exists_2d(hand).squeeze(-1)
        exists_3d_logits = self.projector.head_exists_3d(hand).squeeze(-1)
        exists_3d = torch.sigmoid(exists_3d_logits)

        soma_pred = self.soma_head(hand, hand, exists_3d)
        next_c = self.tower.next_cache(caps, latent_win.shape[2]) if capture else None
        return dict(
            soma_pred=soma_pred,
            joints2d=j2d[0],  # [T, 2, 21, 2] OpenPose order, normalized [0, 1]
            rootrel_lat=rootrel[0],  # [f, 2, 21, 3] OpenPose order
            exists_2d_logits=exists_2d_logits,
            exists_3d_logits=exists_3d_logits,
            next_cache=next_c,
        )


def list_latent_paths(latent_dir: Path, datasets: list[str], split: str) -> list[Path]:
    paths = []
    for ds in datasets:
        d = latent_dir / ds / split
        if d.exists():
            paths.extend(sorted(d.glob("*.pt")))
    return paths


def sample_window(clip: dict, max_latents: int, rng: random.Random, force_start: int | None = None):
    latent = clip["latent"]  # [48, F_lat, H/16, W/16]
    f_total = latent.shape[1]
    t_total = clip["gt_joints21"].shape[0]
    intr = clip["intr"].numpy()  # [T, 4]
    canvas = tuple(clip["canvas"])

    if force_start is not None:
        l0 = force_start
    elif f_total <= max_latents:
        l0 = 0
    else:
        # 25% chance to start at l0=0 (first-window regime), 75% interior causal continuation windows
        l0 = 0 if rng.random() < 0.25 else rng.randint(1, f_total - max_latents)

    if l0 == 0:
        f_win = min(max_latents, f_total)
        lat_win = latent[:, 0:f_win]
        lead = 0
        start = 0
        n_frames = min(t_total, 1 + 4 * (f_win - 1))
        feat_len = f_win
    else:
        f_win = min(max_latents, f_total - l0)
        lat_win = latent[:, l0 - 1 : l0 + f_win]
        lead = -1
        start = 4 * l0 - 3
        n_frames = min(t_total - start, 4 * f_win)
        feat_len = f_win + 1

    ids = np.clip(start + lead + 4 * np.arange(feat_len), 0, len(intr) - 1)
    intr_lat = [tuple(map(float, row)) for row in intr[ids]]
    return dict(
        lat_win=lat_win,
        lead=lead,
        start=start,
        n_frames=n_frames,
        intr_lat=intr_lat,
        intr_frames=clip["intr"][start : start + n_frames],
        canvas=canvas,
        gt_joints21=clip["gt_joints21"][start : start + n_frames],
        gt_valid=clip["gt_valid"][start : start + n_frames],
        lat_frame_ids=ids,
    )


def estimate_root_from_2d(
    rel: torch.Tensor,
    uv_px: torch.Tensor,
    intr4: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiably estimate camera-space wrist translation from 2D rays.

    For each joint, ``T_x - q_x T_z = q_x r_z - r_x`` and
    ``T_y - q_y T_z = q_y r_z - r_y``. Solving the stacked linear system
    provides a metric-depth constraint without calling the CPU root solver.
    """
    fx = intr4[:, None, None, 0].clamp_min(1e-6)
    fy = intr4[:, None, None, 1].clamp_min(1e-6)
    cx = intr4[:, None, None, 2]
    cy = intr4[:, None, None, 3]
    qx = (uv_px[..., 0] - cx) / fx
    qy = (uv_px[..., 1] - cy) / fy
    rx, ry, rz = rel.unbind(-1)
    one = torch.ones_like(qx)
    zero = torch.zeros_like(qx)
    ax = torch.stack((one, zero, -qx), dim=-1)
    ay = torch.stack((zero, one, -qy), dim=-1)
    bx = qx * rz - rx
    by = qy * rz - ry
    a = torch.cat((ax, ay), dim=-2)
    b = torch.cat((bx, by), dim=-1)
    row_valid = valid[..., None].expand_as(qx)
    row_valid = torch.cat((row_valid, row_valid), dim=-1)
    row_valid &= torch.isfinite(a).all(-1) & torch.isfinite(b)
    weight = row_valid.to(rel.dtype)
    a = torch.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    b = torch.nan_to_num(b, nan=0.0, posinf=0.0, neginf=0.0)
    aw = a * weight[..., None]
    lhs = torch.einsum("...ji,...jk->...ik", a, aw)
    rhs = torch.einsum("...ji,...j->...i", a, weight * b)
    reg = torch.diag(torch.as_tensor((1e-6, 1e-6, 1e-5), dtype=rel.dtype, device=rel.device))
    translation = torch.linalg.solve(lhs + reg, rhs.unsqueeze(-1)).squeeze(-1)
    enough = row_valid[..., : qx.shape[-1]].sum(-1) >= 3
    return translation, enough


def focal_bce_with_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    pos_weight: float = 1.0,
    gamma: float = 0.0,
) -> torch.Tensor:
    """Class-weighted focal BCE for the 2D/3D presence heads."""
    pw = logits.new_tensor(float(pos_weight)).clamp_min(1.0)
    bce = F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction="none", pos_weight=pw)
    prob = torch.sigmoid(logits.float())
    pt = prob * target.float() + (1.0 - prob) * (1.0 - target.float())
    return (bce * (1.0 - pt).clamp_min(0.0).pow(float(gamma))).mean()


def compute_phase2_loss(out, win, soma_model, bone_c, bone_p, joint_weights, openpose_idx, args, device):
    gt = win["gt_joints21"].to(device)  # [T, 2, 21, 3] MANO order
    valid = win["gt_valid"].to(device)  # [T, 2] bool
    gt_rel = torch.nan_to_num(gt - gt[:, :, :1], nan=0.0)

    # 1. Differentiable SOMA-X FK (float32, TF32 off for precision)
    with tf32(False):
        pred_rel, _ = soma_model_fk(soma_model, out["soma_pred"])

    denom = valid.float().sum().clamp_min(1.0)
    per_j = F.smooth_l1_loss(pred_rel * 1000.0, gt_rel * 1000.0, beta=5.0, reduction="none")
    per_j = (per_j * joint_weights).sum(dim=(-1, -2)) / joint_weights.sum()
    joint_loss = (per_j * valid.float()).sum() / denom

    pred_bones = (pred_rel[:, :, bone_c] - pred_rel[:, :, bone_p]) * 1000.0
    gt_bones = (gt_rel[:, :, bone_c] - gt_rel[:, :, bone_p]) * 1000.0
    bone_loss = ((pred_bones - gt_bones).abs().mean(dim=(-1, -2)) * valid.float()).sum() / denom

    if pred_rel.shape[0] > 1:
        vm = (valid[1:] & valid[:-1]).float()
        vel_loss = (((pred_rel[1:] - pred_rel[:-1]) - (gt_rel[1:] - gt_rel[:-1])).abs().mean(dim=(-1, -2)) * 1000.0 * vm).sum() / vm.sum().clamp_min(1.0)
    else:
        vel_loss = pred_rel.new_zeros(())

    pca_reg = (out["soma_pred"]["pca_pose"].square().mean(dim=-1) * valid.float()).sum() / denom
    res_reg = (out["soma_pred"]["res_expmap"].square().mean(dim=(-1, -2)) * valid.float()).sum() / denom
    id_reg = out["soma_pred"]["identity"].square().mean()

    # 2. 2D projection loss on Projector.joints2d (OpenPose order, normalized [0, 1])
    intr_f = win["intr_frames"].to(device)  # [T, 4]
    w_px, h_px = float(win["canvas"][0]), float(win["canvas"][1])
    gt_op = gt[:, :, openpose_idx]  # [T, 2, 21, 3]
    z_ok = valid.unsqueeze(-1) & (gt_op[..., 2] > 0.05) & torch.isfinite(gt_op).all(-1)
    safe_z = gt_op[..., 2].clamp_min(0.05)
    u = (gt_op[..., 0] * intr_f[:, 0, None, None] / safe_z + intr_f[:, 2, None, None]) / w_px
    v = (gt_op[..., 1] * intr_f[:, 1, None, None] / safe_z + intr_f[:, 3, None, None]) / h_px
    gt_2d = torch.stack((u, v), dim=-1)
    in_bounds = z_ok & (u >= -0.2) & (u <= 1.2) & (v >= -0.2) & (v <= 1.2)
    j2d_err = F.smooth_l1_loss(out["joints2d"].float(), torch.nan_to_num(gt_2d, nan=0.0), beta=0.02, reduction="none").mean(dim=-1)
    loss_2d = (j2d_err * in_bounds.float()).sum() / in_bounds.float().sum().clamp_min(1.0)

    # 3. Auxiliary 3D root-relative loss on Projector.head_joint_3d (at latent timestamps)
    lat_ids = torch.as_tensor(win["lat_frame_ids"] - win["start"], dtype=torch.long, device=device).clamp(0, gt.shape[0] - 1)
    gt_lat_op = gt_rel[lat_ids][:, :, openpose_idx]  # [f, 2, 21, 3]
    v_lat = valid[lat_ids].float()
    loss_aux3d = (F.smooth_l1_loss(out["rootrel_lat"].float() * 1000.0, gt_lat_op * 1000.0, beta=5.0, reduction="none").mean(dim=(-1, -2)) * v_lat).sum() / v_lat.sum().clamp_min(1.0)

    # 4. Camera-space root/depth constraint. The inference root solver is not
    # differentiable, so supervise a differentiable least-squares translation.
    gt_2d_mano = gt_2d[..., torch.argsort(openpose_idx), :]
    root_t, root_enough = estimate_root_from_2d(
        pred_rel,
        gt_2d_mano * torch.tensor((w_px, h_px), dtype=gt_2d.dtype, device=device),
        intr_f,
        valid,
    )
    pred_cam = pred_rel + root_t.unsqueeze(-2)
    gt_cam = torch.nan_to_num(gt.float(), nan=0.0)
    cam_per_joint = F.smooth_l1_loss(pred_cam.float() * 1000.0, gt_cam * 1000.0, beta=5.0, reduction="none").mean(-1)
    cam_per_hand = cam_per_joint.mean(-1)
    cam_mask = valid.float() * root_enough.float()
    loss_cam = (cam_per_hand * cam_mask).sum() / cam_mask.sum().clamp_min(1.0)

    # 5. Presence loss with optional positive weighting and focal modulation.
    v_f = valid.float()
    loss_exist = 0.5 * (
        focal_bce_with_logits(out["exists_2d_logits"], v_f, args.exist_pos_weight, args.exist_focal_gamma)
        + focal_bce_with_logits(out["exists_3d_logits"], v_f, args.exist_pos_weight, args.exist_focal_gamma)
    )

    total = (
        joint_loss
        + args.w_bone * bone_loss
        + args.w_vel * vel_loss
        + args.w_pca * pca_reg
        + args.w_res * res_reg
        + args.w_id * id_reg
        + args.w_2d * loss_2d
        + args.w_aux3d * loss_aux3d
        + args.w_cam * loss_cam
        + args.w_exist * loss_exist
    )
    return total, dict(
        loss=float(total.item()),
        joint=float(joint_loss.item()),
        bone=float(bone_loss.item()),
        loss2d=float(loss_2d.item()),
        aux3d=float(loss_aux3d.item()),
        cam=float(loss_cam.item()),
        exist=float(loss_exist.item()),
    )


def soma_model_fk(soma_model: SomaHandModel, pred: dict[str, torch.Tensor]):
    """Clip-consistent differentiable SOMA-X FK for a single chunk `[T, 2, ...]`."""
    t = pred["global_orient"].shape[0]
    joints_sides, rots_sides = [], []
    idx21 = soma_model._to_mano21_idx
    for side in (0, 1):
        wrist = pred["global_orient"][:, side]
        pca = pred["pca_pose"][:, side]
        res = pred["res_expmap"][:, side]
        rotmats = soma_model.pose_pcas[side].decode(wrist, pca, residual_expmap=res, wrist_is_matrix=True)
        identity = pred["identity"][side : side + 1]
        layer = soma_model.layers[side]
        layer.prepare_identity(identity, repose_to_bind_pose=False)
        bt = layer._cached_bind_transforms_world
        rs = layer._cached_rest_shape
        if bt.shape[0] == 1 and t > 1:
            layer.batched_skinning.rebind(bt.expand(t, -1, -1, -1), rs.expand(t, -1, -1))
        j25 = layer.pose(rotmats, pose2rot=False, apply_correctives=False, absolute_pose=True, global_translation=None, fk_only=True).joints
        joints_sides.append(j25[:, idx21])
        rots_sides.append(rotmats)
    return torch.stack(joints_sides, dim=1), torch.stack(rots_sides, dim=1)


@torch.no_grad()
def evaluate_test(raw_model: Phase2Model, soma_model: SomaHandModel, test_paths: list[Path], max_latents: int, device: torch.device, max_clips: int = 60) -> dict:
    raw_model.eval()
    by_ds = {}
    all_w, all_pa = [], []
    if max_clips > 0 and len(test_paths) > max_clips:
        # Stratify evenly across datasets so every dataset contributes to best-checkpoint selection
        grouped: dict[str, list[Path]] = {}
        for p in test_paths:
            ds_name = p.parents[1].name
            grouped.setdefault(ds_name, []).append(p)
        per_ds = max(1, max_clips // max(1, len(grouped)))
        eval_paths = []
        for ds_name in sorted(grouped):
            ds_list = grouped[ds_name]
            stride = max(1, len(ds_list) // per_ds)
            eval_paths.extend(ds_list[::stride][:per_ds])
    else:
        eval_paths = test_paths
    for p in eval_paths:
        clip = torch.load(p, map_location="cpu", weights_only=False)
        ds = clip["dataset"]
        f_total = clip["latent"].shape[1]
        t_total = clip["gt_joints21"].shape[0]
        # Evaluate sliding non-overlapping causal windows over the full test clip
        l0 = 0
        pred_parts, gt_parts, val_parts = [], [], []
        cache = None
        while l0 < f_total:
            win = sample_window(clip, max_latents, random.Random(0), force_start=l0)
            if win["n_frames"] < 2:
                break
            lat_in = win["lat_win"][None].to(device).float()
            out = raw_model.forward_chunk(lat_in, win["lead"], win["n_frames"], win["intr_lat"], win["canvas"], cache=cache, capture=True)
            cache = out["next_cache"]
            with tf32(False):
                rel, _ = soma_model_fk(soma_model, out["soma_pred"])
            pred_parts.append(rel.cpu().numpy())
            gt = win["gt_joints21"].numpy()
            gt_parts.append(gt - gt[:, :, :1])
            val_parts.append(win["gt_valid"].numpy())
            l0 = max_latents if l0 == 0 else l0 + max_latents

        if not pred_parts:
            continue
        p_all = np.concatenate(pred_parts, axis=0)
        g_all = np.concatenate(gt_parts, axis=0)
        v_all = np.concatenate(val_parts, axis=0)
        if not v_all.any():
            continue
        pv = p_all[v_all].astype(np.float64)
        gv = g_all[v_all].astype(np.float64)
        w_e = np.linalg.norm(pv - gv, axis=-1) * 1000.0
        pa_e = np.linalg.norm(procrustes_align(pv, gv) - gv, axis=-1) * 1000.0
        all_w.append(w_e)
        all_pa.append(pa_e)
        by_ds.setdefault(ds, ([], []))
        by_ds[ds][0].append(w_e)
        by_ds[ds][1].append(pa_e)

    res = dict(
        overall_w_mpjpe_mm=float(np.concatenate(all_w).mean()) if all_w else float("nan"),
        overall_pa_mpjpe_mm=float(np.concatenate(all_pa).mean()) if all_pa else float("nan"),
        per_dataset={
            ds: dict(
                w_mpjpe_mm=float(np.concatenate(ws).mean()),
                pa_mpjpe_mm=float(np.concatenate(pas).mean()),
                hands=int(sum(len(x) for x in ws)),
            )
            for ds, (ws, pas) in sorted(by_ds.items())
        },
    )
    raw_model.train()
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent-dir", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", default=["h2o", "arctic", "hot3d"])
    parser.add_argument("--init-soma-head", type=Path, default=None)
    parser.add_argument("--init-tower-lora", type=Path, default=None)
    parser.add_argument("--init-projector", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/phase2_lora_soma"))
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--max-latents", type=int, default=21)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr-lora", type=float, default=5e-5)
    parser.add_argument("--lr-proj", type=float, default=1e-4)
    parser.add_argument("--lr-soma", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--w-bone", type=float, default=1.0)
    parser.add_argument("--w-vel", type=float, default=0.5)
    parser.add_argument("--w-pca", type=float, default=0.05)
    parser.add_argument("--w-res", type=float, default=2.0)
    parser.add_argument("--w-id", type=float, default=0.05)
    parser.add_argument("--w-2d", type=float, default=25.0)
    parser.add_argument("--w-aux3d", type=float, default=0.25)
    parser.add_argument("--w-cam", type=float, default=0.0,
                        help="Weight for differentiable camera-space root/depth loss")
    parser.add_argument("--w-exist", type=float, default=0.5)
    parser.add_argument("--exist-pos-weight", type=float, default=1.0,
                        help="Positive-class weight for presence BCE")
    parser.add_argument("--exist-focal-gamma", type=float, default=0.0,
                        help="Focal gamma for presence loss")
    parser.add_argument("--ar-rollout", action="store_true", help="Enable Stage 2b 2-window causal KV-cache rollout training")
    parser.add_argument("--eval-max-clips", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size > 1:
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    rank = get_rank()

    rng = random.Random(args.seed + rank * 997)
    np.random.seed(args.seed + rank * 997)
    torch.manual_seed(args.seed + rank * 997)

    cfg = yaml.safe_load((REPO_ROOT / "vidihand_v2" / "config.yaml").read_text())
    train_paths = list_latent_paths(args.latent_dir, args.datasets, "train")
    test_paths = list_latent_paths(args.latent_dir, args.datasets, "test")
    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Phase 2 {'AR' if args.ar_rollout else 'Chunk'} DDP | world={world_size}] "
              f"train_clips={len(train_paths)}, test_clips={len(test_paths)}, datasets={args.datasets}", flush=True)
    if not train_paths:
        raise RuntimeError(f"No training latent files found under {args.latent_dir}")

    # Resolve SOMA-X assets directory once on rank 0 so 8 DDP ranks never hammer HF Hub simultaneously.
    from soma import get_assets_dir

    if rank == 0:
        soma_root_str = str(get_assets_dir())
    else:
        soma_root_str = ""
    if is_dist():
        obj = [soma_root_str]
        dist.broadcast_object_list(obj, src=0)
        soma_root_str = obj[0]

    # Pure PyTorch skinning mode avoids Warp CUDA allocator conflicts under multi-GPU DDP.
    soma_model = SomaHandModel(device=device, lod="low", mode="torch", apply_correctives=False, data_root=soma_root_str)
    raw_model = Phase2Model(cfg, device=device, ar_rollout=args.ar_rollout)
    raw_model.load_phase2_weights(
        soma_head_path=args.init_soma_head,
        tower_lora_path=args.init_tower_lora,
        projector_path=args.init_projector,
    )

    lora_params = [p for p in raw_model.tower.parameters() if p.requires_grad]
    proj_params = [p for p in raw_model.projector.parameters() if p.requires_grad]
    soma_params = [p for p in raw_model.soma_head.parameters() if p.requires_grad]
    if rank == 0:
        print(
            f"Trainable params: Tower LoRA={sum(p.numel() for p in lora_params)/1e6:.2f}M, "
            f"Projector={sum(p.numel() for p in proj_params)/1e6:.2f}M, "
            f"SomaHead={sum(p.numel() for p in soma_params)/1e6:.2f}M",
            flush=True,
        )

    model = (
        DDP(raw_model, device_ids=[local_rank], output_device=local_rank, broadcast_buffers=False, static_graph=True)
        if world_size > 1
        else raw_model
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr_lora},
            {"params": proj_params, "lr": args.lr_proj},
            {"params": soma_params, "lr": args.lr_soma},
        ],
        weight_decay=args.weight_decay,
    )

    def lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    bone_c = torch.as_tensor(BONE_CHILDREN, dtype=torch.long, device=device)
    bone_p = torch.as_tensor(BONE_PARENTS, dtype=torch.long, device=device)
    jw = torch.ones(21, 1, device=device)
    jw[list(FINGERTIP_IDX)] = 1.5
    joint_weights = jw.view(1, 1, 21, 1)
    openpose_idx = torch.as_tensor(OPENPOSE_ORDER, dtype=torch.long, device=device)

    # Initial zero-step evaluation on rank 0
    best_pa = float("inf")
    history = []
    if rank == 0:
        if test_paths:
            m0 = evaluate_test(raw_model, soma_model, test_paths, args.max_latents, device, max_clips=args.eval_max_clips)
            print(f"[step 00000] init test: W={m0['overall_w_mpjpe_mm']:.2f}mm PA={m0['overall_pa_mpjpe_mm']:.2f}mm | {m0['per_dataset']}", flush=True)
            best_pa = m0["overall_pa_mpjpe_mm"]
            history.append(dict(step=0, **m0))
        # Seed *_best.safetensors with initial weights so downstream eval always finds a valid checkpoint.
        save_file(raw_model.tower_adapter_state_dict(), str(args.out_dir / "tower_lora_best.safetensors"))
        save_file({k: v.detach().cpu().contiguous() for k, v in raw_model.projector.state_dict().items()}, str(args.out_dir / "projector_best.safetensors"))
        save_file({k: v.detach().cpu().contiguous() for k, v in raw_model.soma_head.state_dict().items()}, str(args.out_dir / "soma_head_best.safetensors"))
    if is_dist():
        dist.barrier()

    model.train()
    t0 = time.time()
    recent = []

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        for micro in range(args.grad_accum):
            # Sample a clip with at least 1 valid hand in the sampled window
            win1 = win2 = None
            for _ in range(200):
                clip = torch.load(train_paths[rng.randrange(len(train_paths))], map_location="cpu", weights_only=False)
                if args.ar_rollout:
                    if clip["latent"].shape[1] < args.max_latents + 4:
                        continue
                    max_l0 = max(0, clip["latent"].shape[1] - 2 * args.max_latents)
                    l0 = 0 if max_l0 == 0 or rng.random() < 0.35 else rng.randint(1, max_l0)
                    win1 = sample_window(clip, args.max_latents, rng, force_start=l0)
                    l1 = args.max_latents if l0 == 0 else l0 + args.max_latents
                    win2 = sample_window(clip, args.max_latents, rng, force_start=l1)
                    if win2["n_frames"] >= 4 and win2["gt_valid"].any():
                        break
                else:
                    win1 = sample_window(clip, args.max_latents, rng)
                    win2 = None
                    if win1["n_frames"] >= 4 and win1["gt_valid"].any():
                        break

            sync_ctx = model.no_sync() if (world_size > 1 and micro < args.grad_accum - 1) else torch.enable_grad()
            with sync_ctx:
                if args.ar_rollout and win2 is not None:
                    # Window 1 detached to build causal KV cache; backprop through Window 2 with AR attention
                    with torch.no_grad():
                        out1 = raw_model.forward_chunk(
                            win1["lat_win"][None].to(device).float(),
                            win1["lead"], win1["n_frames"], win1["intr_lat"], win1["canvas"],
                            cache=None, capture=True,
                        )
                    cache = out1["next_cache"]
                    out = model(
                        win2["lat_win"][None].to(device).float(),
                        win2["lead"], win2["n_frames"], win2["intr_lat"], win2["canvas"],
                        cache=cache, capture=False,
                    )
                    loss, st = compute_phase2_loss(out, win2, soma_model, bone_c, bone_p, joint_weights, openpose_idx, args, device)
                else:
                    out = model(
                        win1["lat_win"][None].to(device).float(),
                        win1["lead"], win1["n_frames"], win1["intr_lat"], win1["canvas"],
                        cache=None, capture=False,
                    )
                    loss, st = compute_phase2_loss(out, win1, soma_model, bone_c, bone_p, joint_weights, openpose_idx, args, device)
                (loss / args.grad_accum).backward()
            recent.append(st)

        torch.nn.utils.clip_grad_norm_((*lora_params, *proj_params, *soma_params), 1.5)
        optimizer.step()
        scheduler.step()

        if rank == 0 and (step % args.log_every == 0 or step == 1):
            elapsed = time.time() - t0
            mean_l = float(np.mean([r["loss"] for r in recent]))
            mean_j = float(np.mean([r["joint"] for r in recent]))
            mean_b = float(np.mean([r["bone"] for r in recent]))
            mean_2d = float(np.mean([r["loss2d"] for r in recent]))
            mean_cam = float(np.mean([r["cam"] for r in recent]))
            mean_exist = float(np.mean([r["exist"] for r in recent]))
            vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            print(
                f"[step {step:05d}/{args.steps} | {elapsed:6.1f}s | {elapsed/step:.2f}s/it | vram={vram:.1f}GB | lr_lora={scheduler.get_last_lr()[0]:.2e}] "
                f"loss={mean_l:.2f} j={mean_j:.2f}mm bone={mean_b:.2f}mm "
                f"2d={mean_2d:.4f} cam={mean_cam:.2f}mm exist={mean_exist:.4f}",
                flush=True,
            )
            recent.clear()

        if step % args.eval_every == 0 or step == args.steps:
            if is_dist():
                dist.barrier()
            if rank == 0:
                if test_paths:
                    m = evaluate_test(raw_model, soma_model, test_paths, args.max_latents, device, max_clips=args.eval_max_clips)
                    print(
                        f"[EVAL step {step:05d}] test W={m['overall_w_mpjpe_mm']:.2f}mm PA={m['overall_pa_mpjpe_mm']:.2f}mm | {m['per_dataset']}",
                        flush=True,
                    )
                    history.append(dict(step=step, **m))
                    if m["overall_pa_mpjpe_mm"] < best_pa:
                        best_pa = m["overall_pa_mpjpe_mm"]
                        save_file(raw_model.tower_adapter_state_dict(), str(args.out_dir / "tower_lora_best.safetensors"))
                        save_file({k: v.detach().cpu().contiguous() for k, v in raw_model.projector.state_dict().items()}, str(args.out_dir / "projector_best.safetensors"))
                        save_file({k: v.detach().cpu().contiguous() for k, v in raw_model.soma_head.state_dict().items()}, str(args.out_dir / "soma_head_best.safetensors"))
                        print(f"  -> saved new best checkpoint (PA-MPJPE={best_pa:.2f}mm)", flush=True)
                save_file(raw_model.tower_adapter_state_dict(), str(args.out_dir / "tower_lora_last.safetensors"))
                save_file({k: v.detach().cpu().contiguous() for k, v in raw_model.projector.state_dict().items()}, str(args.out_dir / "projector_last.safetensors"))
                save_file({k: v.detach().cpu().contiguous() for k, v in raw_model.soma_head.state_dict().items()}, str(args.out_dir / "soma_head_last.safetensors"))
                (args.out_dir / "metrics.json").write_text(json.dumps(dict(best_pa_mpjpe_mm=best_pa, history=history), indent=2))
            if is_dist():
                dist.barrier()

    if is_dist():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
