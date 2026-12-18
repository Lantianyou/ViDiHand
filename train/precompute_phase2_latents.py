#!/usr/bin/env python3
"""Phase 2 offline VAE latent precomputation for 8-GPU DDP joint fine-tuning.

Encodes EgoHandBench videos with the frozen Wan2.2 causal 3D VAE once and saves compact bfloat16
latents + camera intrinsics + GT 21 joints to disk, removing VAE from training VRAM completely.

Example (8 GPUs):
    CUDA_VISIBLE_DEVICES=0 python train/precompute_phase2_latents.py \
        --datasets h2o arctic hot3d --rank 0 --world-size 8
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from safetensors.torch import load_file
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from train.prepare_phase1_cache import ensure_dataset, list_clips
from utils.io import checkpoint, load_sample, model_size, resize as resize_video, tf32
from utils.mano import ManoModel
from vidihand_v2.archs.wan import VAEEncoder


def load_vae(device: torch.device) -> VAEEncoder:
    cfg = yaml.safe_load((REPO_ROOT / "vidihand_v2" / "config.yaml").read_text())
    latents = cfg["stream_latents"]
    vae_cfg = cfg["vae"]
    vdm = load_file(str(checkpoint("vidihand_v2/vdm.safetensors")))
    state = {k[len("vae."):]: v for k, v in vdm.items() if k.startswith("vae.")}
    vae = VAEEncoder(**vae_cfg, first=4 * latents - 3, cont=4 * latents)
    vae.load_state_dict(state, strict=True)
    return vae.eval().requires_grad_(False).to(device, torch.bfloat16)


@torch.no_grad()
@tf32(True)
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["h2o", "arctic", "hot3d"])
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    parser.add_argument("--data-dir", type=Path, default=Path("/data/shared/datasets/egohandbench"))
    parser.add_argument("--out-dir", type=Path, default=Path("/data/shared/datasets/egohandbench_phase2_latents"))
    parser.add_argument("--resize", type=int, default=480)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    args = parser.parse_args()

    if args.rank == 0:
        for ds in args.datasets:
            print(f"[download] ensuring dataset {ds} in {args.data_dir} ...", flush=True)
            ensure_dataset(args.data_dir, ds)
    if args.download_only:
        return

    clips = list_clips(args.data_dir, args.datasets, args.splits)
    shard = clips[args.rank :: args.world_size]
    print(f"[rank {args.rank}/{args.world_size}] total={len(clips)}, shard={len(shard)}", flush=True)

    device = torch.device("cuda")
    vae = load_vae(device)
    mano = ManoModel(device=device)

    done, skipped, failed = 0, 0, 0
    for item in tqdm(shard, desc=f"vae rank {args.rank}", unit="clip"):
        out_path = args.out_dir / item["dataset"] / item["split"] / f"{item['clip_id']}.pt"
        if out_path.exists():
            skipped += 1
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            sample = load_sample(item["mp4"], item["cam"])
            mano_gt = dict(np.load(item["mano"], allow_pickle=True))
            gt_joints21 = mano.mano2joint(mano_gt)
            gt_valid = np.asarray(mano_gt["valid"], bool) & np.isfinite(gt_joints21).all((-1, -2))
            t_min = min(len(sample["video"]), len(gt_joints21))
            if t_min < 5 or not gt_valid[:t_min].any():
                continue

            canvas = model_size(sample["video"].shape[2], sample["video"].shape[1], args.resize)
            video, K = resize_video(sample["video"][:t_min], sample["K"][:t_min], canvas)
            n = len(video)
            padded = 1 + 4 * -(-(n - 1) // 4)
            frames = video[np.minimum(np.arange(padded), n - 1)]
            latent = vae(frames).to(torch.bfloat16).cpu()  # [48, F_lat, H/16, W/16]

            k = np.asarray(K, np.float32)
            intr = np.stack((k[:, 0, 0], k[:, 1, 1], k[:, 0, 2], k[:, 1, 2]), axis=1)

            payload = dict(
                latent=latent,
                intr=torch.from_numpy(intr),
                canvas=(int(canvas[0]), int(canvas[1])),
                gt_joints21=torch.from_numpy(gt_joints21[:n].astype(np.float32)),
                gt_valid=torch.from_numpy(gt_valid[:n]),
                dataset=item["dataset"],
                split=item["split"],
                clip_id=item["clip_id"],
            )
            tmp = out_path.with_suffix(".pt.tmp")
            torch.save(payload, tmp)
            os.replace(tmp, out_path)
            done += 1
        except Exception as exc:
            failed += 1
            print(f"[rank {args.rank}] WARN failed {item['dataset']}/{item['clip_id']}: {exc}", flush=True)
    print(f"[rank {args.rank}] finished: done={done}, skipped={skipped}, failed={failed}", flush=True)


if __name__ == "__main__":
    main()
