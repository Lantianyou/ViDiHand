#!/usr/bin/env python3
"""End-to-end Gate 1 verification: run ViDiHand2 with trained SomaParamHead (ZERO MANO loaded) vs original ViDiHand2 (MANO)."""

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from train.train_phase1_soma_head import procrustes_align
from utils.io import load_sample, save_video
from utils.visualizer import Visualizer
from vidihand_v2.inference import load_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--soma-head", type=Path, required=True)
    parser.add_argument("--tower-lora", type=Path, default=None)
    parser.add_argument("--projector", type=Path, default=None)
    parser.add_argument("--video", type=Path, default=Path("datasets/sample/plant.mp4"))
    parser.add_argument("--camera", type=Path, default=Path("datasets/sample/plant_camera.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/phase1_e2e"))
    parser.add_argument("--lod", default="mid")
    args = parser.parse_args()

    sample = load_sample(args.video, args.camera)

    # 1. Zero-MANO SOMA-X inference
    soma_pipe = load_model(
        device="cuda",
        soma_head_path=args.soma_head,
        soma_lod=args.lod,
        tower_lora_path=args.tower_lora,
        projector_path=args.projector,
    )
    assert soma_pipe.mano is None, "Expected ZERO ManoModel instance when soma_head_path is provided!"
    pred_soma = soma_pipe(sample, hand_model="soma")

    # 2. Original MANO reference inference
    mano_pipe = load_model(device="cuda")
    pred_mano = mano_pipe(sample, hand_model="mano")

    v = pred_soma["joint"]["valid"] & pred_mano["joint"]["valid"]
    js = pred_soma["joint"]["joints3d"][v].astype(np.float64)
    jm = pred_mano["joint"]["joints3d"][v].astype(np.float64)
    cam_err = np.linalg.norm(js - jm, axis=-1) * 1000.0
    w_err = np.linalg.norm((js - js[:, :1]) - (jm - jm[:, :1]), axis=-1) * 1000.0
    pa_err = np.linalg.norm(procrustes_align(js, jm) - jm, axis=-1) * 1000.0
    root_xyz_err = np.linalg.norm(js[:, :1] - jm[:, :1], axis=-1) * 1000.0
    root_z_err = np.abs(js[:, 0, 2] - jm[:, 0, 2]) * 1000.0
    print(f"Zero-MANO ViDiHand2 (SOMA-X) vs Original ViDiHand2 (MANO) on {args.video.name} ({len(js)} valid hands):")
    print("  Note: these are differences between two predictions, not errors against dataset ground truth.")
    print(f"  Camera-space MPJPE diff : {cam_err.mean():.2f} mm")
    print(f"  Wrist root XYZ diff     : {root_xyz_err.mean():.2f} mm")
    print(f"  Wrist root Z diff       : {root_z_err.mean():.2f} mm")
    print(f"  Wrist-rel W-MPJPE diff  : {w_err.mean():.2f} mm")
    print(f"  Procrustes PA-MPJPE diff: {pa_err.mean():.2f} mm")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    vis = Visualizer(backend="cpu")
    save_video(args.out_dir / f"{args.video.stem}_soma_phase1.mp4", vis.render_soma(pred_soma["soma"], sample["video"], sample["K"]), sample["fps"])
    print(f"Saved {args.out_dir / f'{args.video.stem}_soma_phase1.mp4'}")


if __name__ == "__main__":
    main()
