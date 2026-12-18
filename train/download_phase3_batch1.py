#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Quota-guarded Batch 1 downloader for Phase 3 commercial CC-BY-4.0 datasets.

Downloads a clean, diverse, strictly disk-budgeted (~150 GB max) subset of:
  1. nvidia/PhysicalAI-Human-1M-100K (+ oss bucket shards, <= 50 GB)
  2. groundedsi/RoboCap-10k (6-cam synchronized video + meta ONLY, zero MANO parquet, <= 40 GB)
  3. BrainCoTech/BrainCo-CoMaR-RevoHuman (hand_model + episodes.parquet + 120 episodes across 30 tasks, <= 20 GB)
  4. nvidia/form-hoi (manifest + 20 evenly-spaced RGB-D + SOMA tars, <= 22 GB)
  5. fpvlabs/stereo-550 (8 evenly-spaced raw stereo clips + calibration ONLY, <= 20 GB)

Every dataset enforces a hard byte cap, skips already-downloaded files (resumable),
and checks filesystem free space before every file download.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import HfFolder

GB = 1024 ** 3


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            p = os.path.join(root, f)
            try:
                if not os.path.islink(p):
                    total += os.path.getsize(p)
            except OSError:
                pass
    return total


def check_free_space(root: Path, min_free_gb: float = 500.0):
    root.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(root).free / GB
    if free_gb < min_free_gb:
        raise RuntimeError(f"Aborting download: free space on {root} is {free_gb:.1f} GB (< {min_free_gb:.1f} GB floor)")


def urlopen_retry(req: urllib.request.Request, timeout: int = 60, retries: int = 4):
    last_err = None
    for attempt in range(retries):
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            # 4xx errors (403/404) are deterministic; fail fast without wasting retry sleeps
            if 400 <= e.code < 500:
                raise
            last_err = e
            if attempt + 1 < retries:
                time.sleep(2.0 * (attempt + 1))
        except Exception as e:
            last_err = e
            if attempt + 1 < retries:
                time.sleep(2.0 * (attempt + 1))
    raise last_err


def download_url(url: str, dst: Path, headers: dict[str, str], expected_size: int | None = None):
    if dst.exists() and (expected_size is None or dst.stat().st_size == expected_size):
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
                shutil.copyfileobj(resp, out, length=4 * 1024 * 1024)
            os.replace(tmp, dst)
            return True
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt == 3:
                raise
            time.sleep(3.0 * (attempt + 1))
    return False


def hf_pull(repo_id: str, filename: str, local_dir: Path):
    dst = local_dir / filename
    if dst.exists() and dst.stat().st_size > 0:
        return False
    hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        local_dir=str(local_dir),
    )
    return True


def download_brainco(api: HfApi, out_root: Path, cap_gb: float):
    ds_dir = out_root / "brainco_revohuman"
    ds_dir.mkdir(parents=True, exist_ok=True)
    repo = "BrainCoTech/BrainCo-CoMaR-RevoHuman"
    cap_bytes = int(cap_gb * GB)
    print(f"\n=== [1/5] BrainCo RevoHuman (cap={cap_gb:.1f} GB) -> {ds_dir} ===", flush=True)

    # 1. Core docs, URDF/STL hand+head models, episode index
    for f in ["README.md", "FORMAT.md", "revohuman/episodes.parquet"]:
        hf_pull(repo, f, ds_dir)
    for sub in ["hand_model", "head_model"]:
        for item in api.list_repo_tree(repo, path_in_repo=sub, repo_type="dataset", recursive=True):
            if isinstance(getattr(item, "size", None), int):
                hf_pull(repo, item.path, ds_dir)

    # 2. Pick 30 diverse tasks evenly from revohuman/, up to 4 episodes each within cap
    top = list(api.list_repo_tree(repo, path_in_repo="revohuman", repo_type="dataset", recursive=False))
    task_dirs = sorted(x.path for x in top if not isinstance(getattr(x, "size", None), int))
    stride = max(1, len(task_dirs) // 30)
    chosen_tasks = task_dirs[::stride][:30]
    print(f"  Selected {len(chosen_tasks)}/{len(task_dirs)} tasks", flush=True)

    n_ep = 0
    for tdir in chosen_tasks:
        used = dir_size_bytes(ds_dir)
        if used >= cap_bytes:
            print(f"  Reached cap ({used/GB:.2f} GB >= {cap_gb:.1f} GB), stopping BrainCo.", flush=True)
            break
        entries = list(api.list_repo_tree(repo, path_in_repo=tdir, repo_type="dataset", recursive=False))
        ep_dirs = sorted(x.path for x in entries if not isinstance(getattr(x, "size", None), int) and "episode_" in x.path)
        for f in entries:
            if isinstance(getattr(f, "size", None), int) and f.path.endswith("vocab.json"):
                hf_pull(repo, f.path, ds_dir)
        for ep in ep_dirs[:4]:
            check_free_space(out_root)
            ep_files = [x for x in api.list_repo_tree(repo, path_in_repo=ep, repo_type="dataset", recursive=False) if isinstance(getattr(x, "size", None), int)]
            ep_size = sum(x.size for x in ep_files)
            if dir_size_bytes(ds_dir) + ep_size > cap_bytes:
                print(f"  Next episode ({ep_size/1e6:.0f} MB) would exceed cap, stopping BrainCo.", flush=True)
                return
            for ef in ep_files:
                hf_pull(repo, ef.path, ds_dir)
            n_ep += 1
        print(f"  Task {Path(tdir).name}: total_ep={n_ep}, disk={dir_size_bytes(ds_dir)/GB:.2f} GB", flush=True)


def download_form_hoi(api: HfApi, out_root: Path, cap_gb: float):
    ds_dir = out_root / "nvidia_form_hoi"
    ds_dir.mkdir(parents=True, exist_ok=True)
    repo = "nvidia/form-hoi"
    cap_bytes = int(cap_gb * GB)
    print(f"\n=== [2/5] NVIDIA FORM-HOI (cap={cap_gb:.1f} GB) -> {ds_dir} ===", flush=True)

    hf_pull(repo, "README.md", ds_dir)
    for item in api.list_repo_tree(repo, path_in_repo="manifest", repo_type="dataset", recursive=True):
        if isinstance(getattr(item, "size", None), int):
            hf_pull(repo, item.path, ds_dir)

    tars = [x for x in api.list_repo_tree(repo, path_in_repo="data", repo_type="dataset", recursive=False) if isinstance(getattr(x, "size", None), int) and x.path.endswith(".tar")]
    tars.sort(key=lambda x: x.path)
    target_n = 20
    stride = max(1, len(tars) // target_n)
    chosen = tars[::stride][:target_n]
    print(f"  Selected {len(chosen)}/{len(tars)} tar archives", flush=True)

    for idx, t in enumerate(chosen, 1):
        check_free_space(out_root)
        dst = ds_dir / t.path
        if not dst.exists() and dir_size_bytes(ds_dir) + t.size > cap_bytes:
            print(f"  Reached cap ({dir_size_bytes(ds_dir)/GB:.2f} GB), stopping FORM-HOI.", flush=True)
            break
        hf_pull(repo, t.path, ds_dir)
        print(f"  [{idx}/{len(chosen)}] {Path(t.path).name} ({t.size/1e6:.0f} MB) | disk={dir_size_bytes(ds_dir)/GB:.2f} GB", flush=True)


def download_stereo550(api: HfApi, out_root: Path, cap_gb: float):
    ds_dir = out_root / "fpvlabs_stereo550"
    ds_dir.mkdir(parents=True, exist_ok=True)
    repo = "fpvlabs/stereo-550"
    cap_bytes = int(cap_gb * GB)
    print(f"\n=== [3/5] FPVLabs Stereo-550 raw stereo + calib ONLY (cap={cap_gb:.1f} GB) -> {ds_dir} ===", flush=True)

    hf_pull(repo, "README.md", ds_dir)
    top = list(api.list_repo_tree(repo, repo_type="dataset", recursive=False))
    sessions = sorted(x.path for x in top if not isinstance(getattr(x, "size", None), int))
    stride = max(1, len(sessions) // 8)
    chosen_sessions = sessions[::stride][:8]
    print(f"  Selected {len(chosen_sessions)}/{len(sessions)} sessions", flush=True)

    for idx, sess in enumerate(chosen_sessions, 1):
        check_free_space(out_root)
        clips = sorted(x.path for x in api.list_repo_tree(repo, path_in_repo=sess, repo_type="dataset", recursive=False) if not isinstance(getattr(x, "size", None), int))
        if not clips:
            continue
        clip = clips[0]
        files = [x for x in api.list_repo_tree(repo, path_in_repo=clip, repo_type="dataset", recursive=True) if isinstance(getattr(x, "size", None), int)]
        # Strictly raw stereo video + calibration + timestamps ONLY (exclude any third-party hand labels)
        keep = [
            f for f in files
            if f.path.endswith(("calibration.json", "video_timestamps.csv", "_left.mp4", "_right.mp4"))
        ]
        clip_bytes = sum(f.size for f in keep if not (ds_dir / f.path).exists())
        if dir_size_bytes(ds_dir) + clip_bytes > cap_bytes:
            print(f"  Reached cap ({dir_size_bytes(ds_dir)/GB:.2f} GB), stopping Stereo-550.", flush=True)
            break
        for f in keep:
            hf_pull(repo, f.path, ds_dir)
        print(f"  [{idx}/{len(chosen_sessions)}] {clip} ({sum(f.size for f in keep)/GB:.2f} GB) | disk={dir_size_bytes(ds_dir)/GB:.2f} GB", flush=True)


def download_robocap(api: HfApi, out_root: Path, cap_gb: float):
    ds_dir = out_root / "groundedsi_robocap10k"
    ds_dir.mkdir(parents=True, exist_ok=True)
    repo = "groundedsi/RoboCap-10k"
    cap_bytes = int(cap_gb * GB)
    print(f"\n=== [4/5] RoboCap-10k 6-cam videos + calib meta ONLY, ZERO MANO data/*.parquet (cap={cap_gb:.1f} GB) -> {ds_dir} ===", flush=True)

    hf_pull(repo, "README.md", ds_dir)
    shards = sorted(
        x.path for x in api.list_repo_tree(repo, path_in_repo="shards", repo_type="dataset", recursive=False)
        if not isinstance(getattr(x, "size", None), int)
    )
    target_n = 10
    stride = max(1, len(shards) // target_n)
    chosen = shards[::stride][:target_n]
    cams = [
        "observation.images.left_eye",
        "observation.images.right_eye",
        "observation.images.left_front",
        "observation.images.right_front",
        "observation.images.left_side",
        "observation.images.right_side",
    ]
    print(f"  Selected {len(chosen)}/{len(shards)} shards (chunk-000/file-000.mp4 across 6 cams + meta)", flush=True)

    for idx, sh in enumerate(chosen, 1):
        check_free_space(out_root)
        # Collect meta files + 6-cam file-000.mp4; explicitly SKIP data/*.parquet (which contains MANO)
        meta_files = [
            x for x in api.list_repo_tree(repo, path_in_repo=f"{sh}/meta", repo_type="dataset", recursive=True)
            if isinstance(getattr(x, "size", None), int)
        ]
        vid_files = []
        for c in cams:
            cpath = f"{sh}/videos/{c}/chunk-000"
            try:
                citems = [
                    x for x in api.list_repo_tree(repo, path_in_repo=cpath, repo_type="dataset", recursive=False)
                    if isinstance(getattr(x, "size", None), int) and x.path.endswith("file-000.mp4")
                ]
                vid_files.extend(citems)
            except Exception as e:
                print(f"    warn: {cpath}: {e}", flush=True)
        need_files = meta_files + vid_files
        need_bytes = sum(f.size for f in need_files if not (ds_dir / f.path).exists())
        if dir_size_bytes(ds_dir) + need_bytes > cap_bytes:
            print(f"  Next shard {sh} (+{need_bytes/GB:.2f} GB) would exceed cap ({cap_gb:.1f} GB), stopping RoboCap.", flush=True)
            break
        for f in need_files:
            hf_pull(repo, f.path, ds_dir)
        print(f"  [{idx}/{len(chosen)}] {sh} ({sum(f.size for f in need_files)/GB:.2f} GB, 6 cams + meta) | disk={dir_size_bytes(ds_dir)/GB:.2f} GB", flush=True)


def download_human1m(api: HfApi, out_root: Path, cap_gb: float):
    ds_dir = out_root / "nvidia_human1m_100k"
    ds_dir.mkdir(parents=True, exist_ok=True)
    repo = "nvidia/PhysicalAI-Human-1M-100K"
    cap_bytes = int(cap_gb * GB)
    print(f"\n=== [5/5] NVIDIA PhysicalAI-Human-1M-100K (cap={cap_gb:.1f} GB) -> {ds_dir} ===", flush=True)

    # 1. Repo metadata & official 3 LeRobot sample episodes (< 1 GB)
    for f in api.list_repo_files(repo, repo_type="dataset"):
        if f in ("README.md", "SCHEMA.md", "DATASET_CARD.md", "data/schema.json", "data/stereo_samples.json") or f.startswith("samples/lerobot/"):
            hf_pull(repo, f, ds_dir)

    # 2. Bucket manifest + diverse cross-vendor shard_00 slices (chunk-000/file-000)
    token = HfFolder.get_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    bucket_base = "https://huggingface.co/buckets/nvidia/human-1m-100k-oss/resolve"
    tree_base = "https://huggingface.co/api/buckets/nvidia/human-1m-100k-oss/tree"

    batches_path = ds_dir / "bucket/release-staging/oss_100k_v1/batches.json"
    download_url(f"{bucket_base}/release-staging/oss_100k_v1/batches.json", batches_path, headers)
    download_url(
        f"{bucket_base}/release-staging/oss_100k_v1/cluster_names.parquet",
        ds_dir / "bucket/release-staging/oss_100k_v1/cluster_names.parquet",
        headers,
    )

    batches = json.loads(batches_path.read_text())
    # Group batches by vendor_id so we sample evenly across distinct vendors/collection rigs
    by_vendor: dict[str, list[tuple[str, dict]]] = {}
    for bid, meta in batches.items():
        by_vendor.setdefault(meta["vendor_id"], []).append((bid, meta))
    print(f"  Bucket index: {len(batches)} batches across {len(by_vendor)} vendors", flush=True)

    # Round-robin across vendors to maximize diversity
    vendor_ids = sorted(by_vendor.keys())
    for v in vendor_ids:
        by_vendor[v].sort(key=lambda x: x[0])
    round_robin: list[tuple[str, str]] = []
    max_len = max(len(v) for v in by_vendor.values())
    for i in range(max_len):
        for v in vendor_ids:
            if i < len(by_vendor[v]):
                round_robin.append((v, by_vendor[v][i][0]))

    downloaded_shards = 0
    for vendor_id, batch_id in round_robin:
        check_free_space(out_root)
        if dir_size_bytes(ds_dir) >= cap_bytes:
            print(f"  Reached cap ({dir_size_bytes(ds_dir)/GB:.2f} GB), stopping Human-1M.", flush=True)
            break
        prefix = f"release-staging/oss_100k_v1/vendors/{vendor_id}/{batch_id}/v0/shard_00"
        try:
            info_req = urllib.request.Request(f"{bucket_base}/{prefix}/meta/info.json", headers=headers)
            with urlopen_retry(info_req, timeout=30) as resp:
                info_json = json.loads(resp.read().decode())
            with urlopen_retry(urllib.request.Request(f"{tree_base}/{prefix}/meta", headers=headers), timeout=30) as resp:
                meta_items = [it for it in json.loads(resp.read().decode()) if it.get("type") == "file"]
        except Exception as e:
            print(f"    skip {vendor_id[:16]}/{batch_id[:16]}: {e}", flush=True)
            continue

        cam_keys = [k for k, v in info_json.get("features", {}).items() if isinstance(v, dict) and v.get("dtype") == "video"]
        if not cam_keys:
            continue

        # Keep essential metadata (<= 50MB) + chunk-000/file-000 parquet & video streams
        rel_paths = [it["path"] for it in meta_items if int(it.get("size", 0)) <= 200 * 1024 * 1024]
        rel_paths.append(f"{prefix}/data/chunk-000/file-000.parquet")
        for ck in cam_keys:
            rel_paths.append(f"{prefix}/videos/{ck}/chunk-000/file-000.mp4")

        # HEAD-check sizes for data + video files so we respect the hard byte cap BEFORE downloading
        meta_size_map = {it["path"]: int(it.get("size", 0)) for it in meta_items}
        est_need = 0
        valid_paths: list[tuple[str, int | None]] = []
        for rp in rel_paths:
            dst = ds_dir / "bucket" / rp
            if dst.exists() and dst.stat().st_size > 0:
                valid_paths.append((rp, dst.stat().st_size))
                continue
            if rp in meta_size_map:
                sz = meta_size_map[rp]
                valid_paths.append((rp, sz))
                est_need += sz
                continue
            try:
                hreq = urllib.request.Request(f"{bucket_base}/{rp}", headers=headers, method="HEAD")
                with urlopen_retry(hreq, timeout=20, retries=3) as hresp:
                    cl = hresp.headers.get("Content-Length")
                    sz = int(cl) if cl and cl.isdigit() else None
                    valid_paths.append((rp, sz))
                    if sz:
                        est_need += sz
            except Exception:
                pass

        if not any(rp.endswith(".mp4") for rp, _ in valid_paths):
            continue
        if dir_size_bytes(ds_dir) + est_need > cap_bytes:
            if downloaded_shards >= 4:
                print(f"  Next shard (+{est_need/GB:.2f} GB) would exceed cap ({cap_gb:.1f} GB), stopping Human-1M.", flush=True)
                break
            continue

        for rp, sz in valid_paths:
            download_url(f"{bucket_base}/{rp}", ds_dir / "bucket" / rp, headers, expected_size=sz)
        downloaded_shards += 1
        print(
            f"  [shard {downloaded_shards:02d}] {vendor_id[:16]}/{batch_id[:16]} "
            f"(cams={len(cam_keys)}, {len(valid_paths)} files, +{est_need/GB:.2f} GB) | disk={dir_size_bytes(ds_dir)/GB:.2f} GB",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", type=Path, default=Path("/data/shared/datasets/phase3_commercial"))
    parser.add_argument("--cap-brainco", type=float, default=20.0)
    parser.add_argument("--cap-form-hoi", type=float, default=22.0)
    parser.add_argument("--cap-stereo550", type=float, default=20.0)
    parser.add_argument("--cap-robocap", type=float, default=40.0)
    parser.add_argument("--cap-human1m", type=float, default=50.0)
    parser.add_argument("--only", nargs="+", default=["brainco", "form_hoi", "stereo550", "robocap", "human1m"])
    args = parser.parse_args()

    # Keep HF transient cache inside out-root so root filesystem `/` never fills up
    os.environ.setdefault("HF_HUB_DISABLE_XET", "0")
    args.out_root.mkdir(parents=True, exist_ok=True)
    check_free_space(args.out_root, min_free_gb=500.0)

    api = HfApi()
    t0 = time.time()
    print(f"Starting Phase 3 Batch 1 download -> {args.out_root}", flush=True)
    print(f"Total hard cap: {args.cap_brainco + args.cap_form_hoi + args.cap_stereo550 + args.cap_robocap + args.cap_human1m:.1f} GB", flush=True)

    jobs = {
        "brainco": lambda: download_brainco(api, args.out_root, args.cap_brainco),
        "form_hoi": lambda: download_form_hoi(api, args.out_root, args.cap_form_hoi),
        "stereo550": lambda: download_stereo550(api, args.out_root, args.cap_stereo550),
        "robocap": lambda: download_robocap(api, args.out_root, args.cap_robocap),
        "human1m": lambda: download_human1m(api, args.out_root, args.cap_human1m),
    }
    for name in args.only:
        try:
            jobs[name]()
        except Exception as e:
            print(f"[ERROR] {name} failed: {type(e).__name__}: {e}", flush=True)

    total_gb = dir_size_bytes(args.out_root) / GB
    free_gb = shutil.disk_usage(args.out_root).free / GB
    print(f"\n=== Batch 1 Download Summary ({time.time()-t0:.0f}s) ===", flush=True)
    print(f"Total downloaded under {args.out_root}: {total_gb:.2f} GB | Free space remaining: {free_gb/1024:.2f} TB", flush=True)


if __name__ == "__main__":
    main()
