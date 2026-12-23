# ViDiHand: The Surprising Effectiveness of Video Diffusion Models for Hand Motion Reconstruction

<p align="center">
<a href="https://github.com/NTUYWANG103">Yuxi Wang</a>, <a href="https://scholar.google.com/citations?user=t2LceXoAAAAJ&hl=en">Chengkai Jin</a>, <a href="https://scholar.google.com/citations?user=1974qvQAAAAJ&hl=en">Yufei Liu</a>, <a href="https://vicky0522.github.io/Wenqi-Ouyang/">Wenqi Ouyang</a>, <a href="https://wtybest.github.io/">Tianyi Wei</a>, <a href="https://dr.ntu.edu.sg/browse?type=author&value=Zeng,+Zhiwei">Zhiwei Zeng</a>, <a href="https://scholar.google.com/citations?user=QNkS4KEAAAAJ&hl=zh-CN">Siyuan Huang</a>, <a href="https://personal.ntu.edu.sg/zqshen/">Zhiqi Shen</a>, <a href="https://xingangpan.github.io/">Xingang Pan</a>
</p>

<p align="center">Nanyang Technological University &nbsp;·&nbsp; Shanghai Jiao Tong University</p>

<p align="center">
<a href="https://arxiv.org/abs/2606.30308"><img src='https://img.shields.io/badge/arXiv-2606.30308-b31b1b.svg'></a>
<a href="https://vidihand.github.io/"><img src='https://img.shields.io/badge/Project-Page-green.svg'></a>
<a href="https://huggingface.co/spaces/WANG-XIXI/ViDiHand2"><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Demo-yellow'></a>
<a href="https://huggingface.co/WANG-XIXI/ViDiHand"><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-yellow'></a>
<a href="https://huggingface.co/lantianyou/ViDiHand2-SOMA"><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-SOMA--X%20Head-blue'></a>
</p>

<div align="center">
  <video src="https://github.com/user-attachments/assets/62c8ce5c-8ae2-413d-9976-19005385d5b4" width="100%" controls></video>
</div>

## Latest News

- **[2026-12]** **ViDiHand2-SOMA (M11-A)** is released: a lightweight (`1.66M` params / `6.4 MB`) native **SOMA-X 25-joint** parametric hand head on top of frozen ViDiHand2, achieving **`20.40 mm`** Fused / **`20.62 mm`** Strict-FK Bench-3 camera-space error on full 120-video EgoHandBench with **zero MANO dependency at inference**. Weights: [🤗 `lantianyou/ViDiHand2-SOMA`](https://huggingface.co/lantianyou/ViDiHand2-SOMA) · [GitHub Release `v0.1.0-soma-m11a`](https://github.com/Lantianyou/ViDiHand/releases/tag/v0.1.0-soma-m11a).
- **[2026-11]** ViDiHand2 is released. <a href="https://arxiv.org/abs/2611.30597"><img src='https://img.shields.io/badge/arXiv-2611.30597-b31b1b.svg'></a> <a href="https://vidihand2.github.io/"><img src='https://img.shields.io/badge/Project-Page-green.svg'></a>

## Installation

```bash
conda create -n vidihand python=3.10 -y && conda activate vidihand
pip install -r requirements.txt
```

For native **SOMA-X 25-joint** inference and mesh rendering (Apache-2.0 hand model, no `MANO_RIGHT.pkl` or `smplx` required):

```bash
pip install -r requirements-soma.txt
```

## Quick Start

### Native SOMA-X 25-Joint Inference (Zero-MANO, Recommended)

```python
from utils.io import load_sample, save_video
from utils.visualizer import Visualizer
from vidihand_v2.inference import load_model

sample = load_sample("datasets/sample/plant.mp4", "datasets/sample/plant_camera.json")
model = load_model(hand_model="soma")  # auto-downloads 6.4 MB M11-A SOMA-25 head + official ViDiHand2 backbone
prediction = model(sample)

# Render native left/right SOMA-X hand meshes (zero x-mirror hack, zero MANO)
viz = Visualizer()
frames = viz.render_soma(prediction["soma"], sample["video"], sample["K"])
save_video("results/vidihand_v2_soma/plant/soma_mesh.mp4", frames, sample["fps"])

# Or render the native 25-joint SOMA-X skeleton (includes 4 metacarpals, strict 0.000 mm FK)
soma_joints = dict(joints3d=prediction["soma"]["joints25"], valid=prediction["soma"]["valid"])
skel_frames = viz.render_joints(soma_joints, sample["video"], sample["K"])
save_video("results/vidihand_v2_soma/plant/soma_joints25.mp4", skel_frames, sample["fps"])
```

`prediction["soma"]` contains native left/right SOMA-X parameters (`global_orient [T,2,1,3,3]`, `hand_pose [T,2,24,3,3]`, `pca_pose [T,2,32]`, `identity [T,2,20]`, `cam_trans [T,2,3]`), strict-FK 25-joint coordinates (`joints25 [T,2,25,3]`), and `valid [T,2]`. `prediction["joint"]` remains 100% compatible with the 21-joint MANO-order API (`joints3d [T,2,21,3]`).

### Official MANO Inference (Upstream ViDiHand2)

```python
from utils.io import load_sample, save_video
from utils.visualizer import Visualizer
from vidihand_v2.inference import load_model  # ViDiHand: vidihand_v1.inference

sample = load_sample("datasets/sample/plant.mp4", "datasets/sample/plant_camera.json")
prediction = load_model()(sample)
frames = Visualizer().render_mano(prediction["mano"], sample["video"], sample["K"])
save_video("results/vidihand_v2/plant/mano.mp4", frames, sample["fps"])
```

More examples: [demo.ipynb](demo.ipynb). Gradio demo: `python demo_gradio/app.py`.

## ViDiHand2-SOMA (M11-A) Benchmark

Evaluated on the full **120-video / 81,962-frame** official EgoHandBench test protocol (H2O: 54 videos / 30,439 frames, HOT3D: 29 videos / 25,740 frames, ARCTIC: 37 videos / 25,783 frames). All errors are in millimetres (lower is better; F1 higher is better).

| Model | Hand Model at Inference | H2O `cam-p` | HOT3D `cam-p` | ARCTIC `cam-p` | **Bench-3 `cam-p`** | Bench-3 `W-p` | Bench-3 `PA-p` | Bench-3 `zMAE` | Bench-3 `F1` | Jitter (`mm/f²`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Official ViDiHand2 | MANO | **11.99** | **23.03** | 33.36 | 22.79 | **11.09** | **5.52** | 16.08 | **99.98%** | **1.64** |
| **ViDiHand2-SOMA (M11-A, Fused)** | **SOMA-X 25 (Zero-MANO)** | 12.81 | 23.36 | **25.02** | **20.40** | 11.79 | 6.12 | **13.48** | 99.90% | 1.80 |
| **ViDiHand2-SOMA (M11-A, Strict FK)** | **SOMA-X 25 (Zero-MANO)** | 13.05 | 23.47 | 25.35 | **20.62** | 12.09 | 6.33 | 13.50 | 99.90% | 1.71 |

- **Strict FK consistency**: `0.00000 mm` discrepancy between `prediction["soma"]["joints25"]` and `SomaHandModel.soma2joint(prediction["soma"], subset="25")`.
- **Architecture**: Freezes all 1,187 shared parameters of official ViDiHand2 (Wan2.2 Tower, VAE, Projector, HeatmapReader, Amodal, Evidence, Precision, Gate) and replaces only `ManoHeat` + MANO pose/beta regressors with a `1.66M`-parameter native SOMA-25 head (`SomaM11Head` + 65-bin `SomaHeat` with exact `absolute_pose=True` bind-relative PCA decoding).
- **Fairness note**: `M11-A` was trained on clean egocentric training splits (`H2O`, `HOT3D`, `ARCTIC`, `Human1M`) using offline GPU `mano2soma` SOMA-25 targets (`1.59 mm` mean fit residual). Part of the `-8.34 mm` gain on ARCTIC reflects ARCTIC train-split adaptation and bone-length calibration; wrist-relative (`W-p`) and Procrustes (`PA-p`) errors match official MANO within `0.6–0.7 mm`.

## Checkpoints

The weights download automatically into `checkpoints/` on first use. [`lantianyou/ViDiHand2-SOMA`](https://huggingface.co/lantianyou/ViDiHand2-SOMA) (and its [GitHub Release mirror](https://github.com/Lantianyou/ViDiHand/releases/tag/v0.1.0-soma-m11a)) host **only** the `6.4 MB` native SOMA-25 head weights; upstream ViDiHand2 backbone weights are downloaded directly from `WANG-XIXI/ViDiHand`.

| Model | Size | Weights |
|---|---|---|
| **ViDiHand2-SOMA (M11-A SOMA-25 Head)** | `6.4 MB` | [🤗 Hugging Face](https://huggingface.co/lantianyou/ViDiHand2-SOMA) · [GitHub Release](https://github.com/Lantianyou/ViDiHand/releases/tag/v0.1.0-soma-m11a) |
| ViDiHand2 (Upstream Backbone) | `6.1 GB` | [🤗 Hugging Face](https://huggingface.co/WANG-XIXI/ViDiHand/tree/main/vidihand_v2) |
| ViDiHand | — | [🤗 Hugging Face](https://huggingface.co/WANG-XIXI/ViDiHand/tree/main/vidihand_v1) |

## License & Scope

- **Code**: The SOMA-X integration modules (`utils/soma_hand.py`, `vidihand_v2/archs/soma_heads.py`, `tests/test_soma_phase0.py`) are released under **Apache-2.0**, and `py-soma-x` is **Apache-2.0** (zero MANO runtime dependency).
- **Weights**: `vidihand_v2/soma_head_m11a.safetensors` is released for **research / non-commercial use only**, as it operates on top of the frozen upstream ViDiHand2 backbone and was supervised with offline `mano2soma` targets derived from EgoHandBench training splits. Please adhere to the respective licenses of upstream [ViDiHand](https://github.com/NTUYWANG103/ViDiHand) and [EgoHandBench](https://github.com/NTUYWANG103/EgoHandBench).

## SLAM

Without a camera calibration, record the iPhone's intrinsics or estimate them with one of these tools, then save them in the camera JSON
format of [datasets/sample/](datasets/sample/):

- [iPhone Hardware SDK](https://github.com/NTUYWANG103/Hand2World/tree/master/hand2world_demo/hand2world-cam)
- [ViPE](https://github.com/nv-tlabs/vipe)
- [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3)
- [MoGe](https://github.com/microsoft/MoGe)
- [DROID-SLAM](https://github.com/princeton-vl/DROID-SLAM)

## Citation

If you find our work useful, please consider giving a star and citing:

```bibtex
@misc{wang2026surprisingeffectivenessvideodiffusion,
      title={The Surprising Effectiveness of Video Diffusion Models for Hand Motion Reconstruction},
      author={Yuxi Wang and Chengkai Jin and Yufei Liu and Wenqi Ouyang and Tianyi Wei and Zhiwei Zeng and Siyuan Huang and Zhiqi Shen and Xingang Pan},
      year={2026},
      eprint={2606.30308},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2606.30308},
}

@misc{wang2026vidihand2unifyingvideodiffusion,
      title={ViDiHand2: Unifying Video Diffusion Priors and Hand Geometry for 3D Hand Motion Reconstruction in the Wild},
      author={Yuxi Wang and Yufei Liu and Chengkai Jin and Qingyue Chen and Wenqi Ouyang and Tianyi Wei and Kerui Ren and Siyuan Huang and Zhiqi Shen and Hongsheng Li and Xingang Pan},
      year={2026},
      eprint={2611.30597},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.30597},
}
```
