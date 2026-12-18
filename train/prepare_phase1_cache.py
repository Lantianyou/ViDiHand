#!/usr/bin/env python3
"""Phase 1 feature caching: download EgoHandBench subsets and extract frozen ViDiHand2 hand features + GT joints.

Runs in parallel across multiple GPUs using `--rank` and `--world-size`:
    CUDA_VISIBLE_DEVICES=0 python train/prepare_phase1_cache.py --datasets h2o arctic --rank 0 --world-size 8
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.io import load_sample, model_size, resize as resize_video, tf32
from vidihand_v2.inference import load_model


def ensure_dataset(data_dir: Path, dataset: str) -> Path:
    ds_dir = data_dir / "datasets" / dataset
    if not (ds_dir / "manifests").exists():
        snapshot_download(
            repo_id="WANG-XIXI/EgoHandBench",
            repo_type="dataset",
            local_dir=str(data_dir),
            allow_patterns=[f"datasets/{dataset}/**"],
            max_workers=8,
        )
    return ds_dir


def _resolve_hf_relpath(raw: str) -> str:
    prefix = "hf://datasets/WANG-XIXI/EgoHandBench/"
    return raw[len(prefix):] if raw.startswith(prefix) else raw


def list_clips(data_dir: Path, datasets: list[str], splits: list[str]) -> list[dict]:
    items = []
    for ds in datasets:
        ds_dir = data_dir / "datasets" / ds
        for split in splits:
            manifest = ds_dir / "manifests" / f"{split}.parquet"
            if not manifest.exists():
                continue
            table = pq.read_table(manifest)
            for row in table.to_pylist():
                clip_id = str(row["clip_id"])
                video_val = row.get("video")
                vid_rel = _resolve_hf_relpath(video_val["path"] if isinstance(video_val, dict) else str(video_val))
                cam_rel = _resolve_hf_relpath(str(row["camera_path"]))
                mano_rel = _resolve_hf_relpath(str(row["mano_path"]))
                mp4 = data_dir / vid_rel
                cam = data_dir / cam_rel
                mano = data_dir / mano_rel
                if mp4.exists() and cam.exists() and mano.exists():
                    items.append(dict(dataset=ds, split=split, clip_id=clip_id, mp4=mp4, cam=cam, mano=mano))
    return items


@torch.no_grad()
@tf32(True)
def extract_clip_features(model, sample, resize=480, mode="autoregressive"):
    """Run frozen VAE + Tower + Projector to extract `hand_feat`, `shape_tokens`, `exists_3d`, and MANO baseline `rel`."""
    canvas = model_size(sample["video"].shape[2], sample["video"].shape[1], resize)
    video, K = resize_video(sample["video"], sample["K"], canvas)
    n, height, width = video.shape[:3]
    if n < 2:
        return None
    k = np.asarray(K, np.float32)
    intr = np.stack((k[:, 0, 0], k[:, 1, 1], k[:, 0, 2], k[:, 1, 2]), 1)
    camera = lambda ids: intr[np.clip(ids, 0, len(intr) - 1)]
    frames = lambda a, m: video[np.minimum(np.arange(a, a + m), n - 1)]
    rgb = lambda a, m: torch.as_tensor(frames(a, m), device=model.device)
    ar = mode == "autoregressive"
    windows = model.stream_windows(n)
    padded = 1 + 4 * -(-(n - 1) // 4)
    latent = model.vae(frames(0, padded))

    reads, cache = {}, None

    def read(i):
        nonlocal cache
        if i not in reads:
            reads[i] = model.read(latent[:, windows[i].latents][None].to(model.device).float(), windows[i].lead, cache, ar)
            cache = reads[i][2]
        return reads[i]

    records = []
    for i, (s, _, m, _, _) in enumerate(windows):
        for j in range(i, min(i + 2, len(windows))):
            read(j)
        near = lambda j, b: reads[j][b] if 0 <= j < len(windows) else None
        feats = model.window_features(near(i - 1, 0), reads[i][0], near(i + 1, 0))
        free = model.window_features(near(i - 1, 1), reads[i][1], near(i + 1, 1)) if ar else None
        records.append(model.decode(feats, free, rgb(s, m), s, camera, (width, height)))
        reads.pop(i - 1, None)
    reads.clear()

    rec = {key: torch.cat([r[key] for r in records])[:n] for key in records[0]}
    # Also compute original ViDiHand2 MANO branch wrist-relative 21 joints for direct Phase 1 A/B comparison.
    t = len(rec["exists_3d"])
    R, L = rec["global_orient"].float(), rec["hand_pose"].float()
    betas = rec["frame_betas"].median(0).values[None].expand(t, 2, 10).float().mean(0)
    R, L, betas = model.mano_heat(rec["hand_feat"], rec["shape_tokens"], rec["exists_3d"], R, L, betas)
    mano_rel = torch.stack([model.rel_joints(betas[s][None].expand(t, -1), R[:, s], L[:, s], s == 1) for s in (0, 1)], 1)

    return dict(
        hand_feat=rec["hand_feat"].to(torch.float16).cpu(),
        shape_tokens=rec["shape_tokens"].to(torch.float16).cpu(),
        exists_3d=rec["exists_3d"].float().cpu(),
        mano_rel21=mano_rel.float().cpu(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["h2o", "arctic"])
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    parser.add_argument("--data-dir", type=Path, default=Path("/data/shared/datasets/egohandbench"))
    parser.add_argument("--cache-dir", type=Path, default=Path("/data/shared/datasets/egohandbench_phase1_cache"))
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--max-clips", type=int, default=0, help="Optional cap per split for smoke tests")
    args = parser.parse_args()

    if args.rank == 0:
        for ds in args.datasets:
            print(f"[download] ensuring dataset {ds} in {args.data_dir} ...", flush=True)
            ensure_dataset(args.data_dir, ds)
    if args.download_only:
        return

    clips = list_clips(args.data_dir, args.datasets, args.splits)
    if args.max_clips > 0:
        by_split = {}
        capped = []
        for item in clips:
            key = (item["dataset"], item["split"])
            by_split[key] = by_split.get(key, 0) + 1
            if by_split[key] <= args.max_clips:
                capped.append(item)
        clips = capped

    shard = clips[args.rank :: args.world_size]
    print(f"[rank {args.rank}/{args.world_size}] total clips={len(clips)}, shard={len(shard)}", flush=True)

    model = load_model(device="cuda")
    done, skipped, failed = 0, 0, 0
    for item in tqdm(shard, desc=f"rank {args.rank}", unit="clip"):
        out_path = args.cache_dir / item["dataset"] / item["split"] / f"{item['clip_id']}.pt"
        if out_path.exists():
            skipped += 1
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            sample = load_sample(item["mp4"], item["cam"])
            mano_gt = dict(np.load(item["mano"], allow_pickle=True))
            gt_joints21 = model.mano.mano2joint(mano_gt)
            gt_valid = np.asarray(mano_gt["valid"], bool) & np.isfinite(gt_joints21).all((-1, -2))
            t_min = min(len(sample["video"]), len(gt_joints21))
            if t_min < 2 or not gt_valid[:t_min].any():
                continue
            sample = {
                **sample,
                "video": sample["video"][:t_min],
                "K": sample["K"][:t_min],
                "source_frame_ids": sample["source_frame_ids"][:t_min],
            }
            feats = extract_clip_features(model, sample)
            if feats is None:
                continue
            payload = dict(
                **feats,
                gt_joints21=torch.from_numpy(gt_joints21[:t_min].astype(np.float32)),
                gt_valid=torch.from_numpy(gt_valid[:t_min]),
                dataset=item["dataset"],
                split=item["split"],
                clip_id=item["clip_id"],
            )
            tmp_path = out_path.with_suffix(".pt.tmp")
            torch.save(payload, tmp_path)
            os.replace(tmp_path, out_path)
            done += 1
        except Exception as exc:
            failed += 1
            print(f"[rank {args.rank}] WARN failed {item['dataset']}/{item['clip_id']}: {exc}", flush=True)
    print(f"[rank {args.rank}] finished: done={done}, skipped={skipped}, failed={failed}", flush=True)


if __name__ == "__main__":
    main()
