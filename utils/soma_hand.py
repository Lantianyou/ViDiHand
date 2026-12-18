# SPDX-License-Identifier: Apache-2.0
"""SOMA-X hand model wrapper: native left/right 25-joint SOMAHandLayer, 32-D articulation pose PCA,
mesh/joint forward passes, and batched joint-to-SOMA fitting (zero MANO dependency)."""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from utils.io import tf32

# Canonical SOMAHand 25-joint layout (strict subset of the 78-joint full-body SOMA skeleton):
#   0:     Wrist (root)
#   1-4:   Thumb1, Thumb2, Thumb3, ThumbEnd
#   5-9:   Index1 (metacarpal), Index2 (MCP), Index3 (PIP), Index4 (DIP), IndexEnd
#   10-14: Middle1 (metacarpal), Middle2 (MCP), Middle3 (PIP), Middle4 (DIP), MiddleEnd
#   15-19: Ring1 (metacarpal), Ring2 (MCP), Ring3 (PIP), Ring4 (DIP), RingEnd
#   20-24: Pinky1 (metacarpal), Pinky2 (MCP), Pinky3 (PIP), Pinky4 (DIP), PinkyEnd
SOMA_PARENTS_25 = (
    -1,
    0, 1, 2, 3,
    0, 5, 6, 7, 8,
    0, 10, 11, 12, 13,
    0, 15, 16, 17, 18,
    0, 20, 21, 22, 23,
)

# Finger chains in ViDiHand's semantic order (index, middle, pinky, ring, thumb) and palm joints.
SOMA_FINGERS_25 = (
    (5, 6, 7, 8, 9),
    (10, 11, 12, 13, 14),
    (20, 21, 22, 23, 24),
    (15, 16, 17, 18, 19),
    (1, 2, 3, 4),
)
SOMA_PALM_25 = (0, 6, 11, 21, 16, 1)  # wrist + 5 finger MCP/CMC bases (matches MANO PALM order)
SOMA_METACARPALS_25 = (5, 10, 15, 20)

# SOMA-25 index for each joint in MANO-21 order (wrist, index/middle/pinky/ring/thumb 3-joint chains, then 5 tips).
SOMA_TO_MANO21 = (
    0,
    6, 7, 8,
    11, 12, 13,
    21, 22, 23,
    16, 17, 18,
    1, 2, 3,
    4, 9, 14, 19, 24,
)

# SOMA-25 index for each joint in OpenPose-21 order (wrist, thumb, index, middle, ring, pinky).
SOMA_TO_OPENPOSE21 = (
    0,
    1, 2, 3, 4,
    6, 7, 8, 9,
    11, 12, 13, 14,
    16, 17, 18, 19,
    21, 22, 23, 24,
)

MANO_PALM_21 = (0, 1, 4, 7, 10, 13)
MESH_CHUNK = 512
FIT_CHUNK = 512
SIDES = ("left", "right")


def _rodrigues(aa: torch.Tensor) -> torch.Tensor:
    """Differentiable Rodrigues formula mapping axis-angle [..., 3] to rotation matrices [..., 3, 3]."""
    theta = aa.norm(dim=-1, keepdim=True)
    small = theta < 1e-4
    safe = theta.clamp_min(1e-12)
    a = torch.where(small, 1.0 - theta.square() / 6.0, torch.sin(theta) / safe)
    b = torch.where(small, 0.5 - theta.square() / 24.0, (1.0 - torch.cos(theta)) / safe.square())
    x, y, z = aa.unbind(-1)
    zero = torch.zeros_like(x)
    k = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(*aa.shape[:-1], 3, 3)
    eye = torch.eye(3, device=aa.device, dtype=aa.dtype).expand_as(k)
    return eye + a[..., None] * k + b[..., None] * (k @ k)


def _kabsch(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Batched Kabsch SVD returning rotations [N, 3, 3] mapping centred `source` onto centred `target`."""
    h = torch.einsum("nki,nkj->nij", source, target)
    u, _, vt = torch.linalg.svd(h)
    sign = torch.det(vt.transpose(-1, -2) @ u.transpose(-1, -2))
    one = torch.ones_like(sign)
    return vt.transpose(-1, -2) @ torch.diag_embed(torch.stack((one, one, sign), dim=-1)) @ u.transpose(-1, -2)


def _rotmat_to_axis_angle(rotmat: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices [N, 3, 3] to axis-angle vectors [N, 3] via scipy."""
    from scipy.spatial.transform import Rotation

    rot_np = rotmat.detach().cpu().numpy().astype(np.float64)
    aa = Rotation.from_matrix(rot_np.reshape(-1, 3, 3)).as_rotvec().reshape(*rotmat.shape[:-2], 3)
    return torch.as_tensor(aa, dtype=rotmat.dtype, device=rotmat.device)


def _import_soma():
    """Import SOMAHandLayer and Unit lazily with an actionable installation message."""
    try:
        from soma import SOMAHandLayer, Unit
    except ImportError as error:
        raise ImportError(
            "py-soma-x is required for SomaHandModel. Install it with `pip install py-soma-x` "
            "(Apache-2.0, requires warp-lang; see requirements-soma.txt)."
        ) from error
    return SOMAHandLayer, Unit


class SomaPosePCA(nn.Module):
    """Differentiable decoder for one side's 32-component bind-relative articulation pose PCA in SOMAHand.npz.

    Maps unconstrained wrist axis-angle [B, 3] and PCA coefficients [B, K] (plus optional per-joint
    bind-relative expmap residuals [B, 24, 3]) to 25 absolute local rotation matrices [B, 25, 3, 3]
    matching `SOMAHandLayer.pose(..., pose2rot=False, absolute_pose=True)`.
    """

    def __init__(self, hand_npz: str | Path, hand_type: str, device: torch.device | str = "cpu"):
        super().__init__()
        if hand_type not in SIDES:
            raise ValueError(f"hand_type must be one of {SIDES}, got {hand_type!r}")
        prefix = f"{hand_type}_pose_"
        with np.load(hand_npz, allow_pickle=False) as data:
            mean = np.asarray(data[f"{prefix}mean"], dtype=np.float32)  # (24, 3)
            components = np.asarray(data[f"{prefix}components"], dtype=np.float32)  # (32, 72)
            eigenvalues = np.asarray(data[f"{prefix}eigenvalues"], dtype=np.float32)  # (32,)
            ref_orient = np.asarray(data[f"{prefix}reference_orient"], dtype=np.float32)  # (25, 3, 3)
            ref_orient_parent = np.asarray(data[f"{prefix}reference_orient_parent"], dtype=np.float32)  # (25, 3, 3)

        self.num_components = int(components.shape[0])
        self.register_buffer("mean", torch.from_numpy(mean.reshape(-1)).to(device))
        self.register_buffer("basis", torch.from_numpy(np.sqrt(np.maximum(eigenvalues, 0.0))[:, None] * components).to(device))
        self.register_buffer("ref_orient", torch.from_numpy(ref_orient[1:]).to(device))  # (24, 3, 3)
        self.register_buffer("ref_orient_parent_t", torch.from_numpy(ref_orient_parent[1:].swapaxes(-2, -1)).to(device))  # (24, 3, 3)

    def decode(
        self,
        wrist_rot: torch.Tensor,
        pca_coeffs: torch.Tensor,
        residual_expmap: torch.Tensor | None = None,
        wrist_is_matrix: bool = False,
    ) -> torch.Tensor:
        """Decode wrist orientation + PCA coefficients to [B, 25, 3, 3] absolute local rotation matrices."""
        k = pca_coeffs.shape[-1]
        if k > self.num_components:
            raise ValueError(f"pca_coeffs has {k} dims, exceeding available {self.num_components} components")
        expmaps = (self.mean + pca_coeffs @ self.basis[:k]).reshape(-1, 24, 3)
        if residual_expmap is not None:
            expmaps = expmaps + residual_expmap
        rel_fingers = _rodrigues(expmaps)  # (B, 24, 3, 3)
        abs_fingers = self.ref_orient_parent_t[None] @ rel_fingers @ self.ref_orient[None]
        wrist_mat = wrist_rot if wrist_is_matrix else _rodrigues(wrist_rot)
        return torch.cat((wrist_mat[:, None], abs_fingers), dim=1)


class SomaHandModel:
    """Native left/right SOMA-X parametric hand model (Apache-2.0, zero MANO dependency).

    Provides an interface parallel to `utils.mano.ManoModel` for Phase 0–3 migration:
      - `soma2joint(parameters, subset="21"|"25")` -> `[T, 2, 21|25, 3]`
      - `soma2mesh(parameters)` -> `[T, 2, Vh, 3]`
      - `joint2soma(joints3d, valid, ...)` -> SOMA parameter dict fitted in 32-D articulation PCA + 20-D identity space
    """

    parents_25 = SOMA_PARENTS_25
    fingers_25 = SOMA_FINGERS_25
    palm_25 = SOMA_PALM_25
    to_mano21 = SOMA_TO_MANO21
    to_openpose21 = SOMA_TO_OPENPOSE21

    def __init__(
        self,
        device=None,
        lod: str = "mid",
        data_root: str | Path | None = None,
        mode: str | None = None,
        apply_correctives: bool = False,
    ):
        SOMAHandLayer, Unit = _import_soma()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.lod = lod
        self.apply_correctives = apply_correctives
        # Dense PyTorch skinning works reliably on both CPU and CUDA and keeps autograd straightforward;
        # callers can explicitly pass mode="warp" for Warp-accelerated skinning on CUDA.
        self.mode = mode or ("warp" if self.device.type == "cuda" else "torch")

        layer_kwargs = dict(
            data_root=data_root,
            device=self.device,
            identity_model_type="soma",
            mode=self.mode,
            output_unit=Unit.METERS,
            lod=lod,
        )
        if not apply_correctives:
            layer_kwargs["correctives_model_path"] = None

        self.layers = tuple(
            SOMAHandLayer(hand_type=side, **layer_kwargs).eval().requires_grad_(False)
            for side in SIDES
        )
        self.data_root = Path(self.layers[0].data_root)
        self.num_shape_components = int(self.layers[0].num_shape_components)
        self.faces = tuple(layer.faces.detach().cpu().numpy().astype(np.int64) for layer in self.layers)
        self.num_vertices = tuple(int(layer.bind_shape.shape[0]) for layer in self.layers)

        hand_npz = self.data_root / "SOMAHand.npz"
        self.pose_pcas = tuple(SomaPosePCA(hand_npz, side, device=self.device).eval() for side in SIDES)
        self._to_mano21_idx = torch.as_tensor(SOMA_TO_MANO21, dtype=torch.long, device=self.device)
        self._palm25_idx = torch.as_tensor(SOMA_PALM_25, dtype=torch.long, device=self.device)

    def forward_side(
        self,
        side: int,
        rotations: torch.Tensor,
        identity: torch.Tensor,
        translation: torch.Tensor | None = None,
        fk_only: bool = False,
    ):
        """Differentiable forward pass for one hand (`side`: 0=left, 1=right).

        Args:
            rotations: `[B, 25, 3, 3]` absolute local rotation matrices (index 0 = global wrist rotation).
            identity: `[B, 20]` native SOMA hand identity coefficients.
            translation: optional `[B, 3]` wrist translation in metres.
            fk_only: if True, skips mesh skinning and returns joints/transforms only.
        """
        layer = self.layers[side]
        layer.prepare_identity(identity, repose_to_bind_pose=self.apply_correctives)
        return layer.pose(
            rotations,
            pose2rot=False,
            apply_correctives=self.apply_correctives and not fk_only,
            absolute_pose=True,
            global_translation=translation,
            fk_only=fk_only,
        )

    def _unpack_side(self, parameters: dict, rows: np.ndarray, side: int):
        to_t = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=self.device)
        go = parameters["global_orient"][rows, side]
        hp = parameters["hand_pose"][rows, side]
        rotations = to_t(np.concatenate((go, hp), axis=1))  # (N, 25, 3, 3)
        identity = to_t(parameters["identity"][rows, side])  # (N, K)
        trans = to_t(parameters["cam_trans"][rows, side])  # (N, 3)
        return rotations, identity, trans

    @torch.no_grad()
    def soma2joint(self, parameters: dict, subset: str = "21") -> np.ndarray:
        """Camera-space joints `[T, 2, 21|25, 3]` of a SOMA parameter dict (NaN where invalid).

        `subset="21"` returns joints in MANO-21 order (compatible with ViDiHand evaluators and visualizers);
        `subset="25"` returns the full native SOMA 25-joint skeleton (including the 4 metacarpals).
        """
        if subset not in ("21", "25"):
            raise ValueError(f"subset must be '21' or '25', got {subset!r}")
        num_joints = 21 if subset == "21" else 25
        t = len(parameters["cam_trans"])
        result = np.full((t, 2, num_joints, 3), np.nan, np.float32)
        for side in (0, 1):
            rows = np.flatnonzero(parameters["valid"][:, side])
            for start in range(0, len(rows), MESH_CHUNK):
                batch_rows = rows[start : start + MESH_CHUNK]
                rotations, identity, trans = self._unpack_side(parameters, batch_rows, side)
                joints = self.forward_side(side, rotations, identity, trans, fk_only=True).joints
                if subset == "21":
                    joints = joints[:, self._to_mano21_idx]
                result[batch_rows, side] = joints.cpu().numpy()
        return result

    @torch.no_grad()
    def soma2mesh(self, parameters: dict) -> np.ndarray:
        """Camera-space mesh vertices `[T, 2, Vh, 3]` of a SOMA parameter dict (NaN where invalid)."""
        if self.num_vertices[0] != self.num_vertices[1]:
            raise RuntimeError(f"Mismatched left/right vertex counts: {self.num_vertices}")
        t = len(parameters["cam_trans"])
        result = np.full((t, 2, self.num_vertices[0], 3), np.nan, np.float32)
        for side in (0, 1):
            rows = np.flatnonzero(parameters["valid"][:, side])
            for start in range(0, len(rows), MESH_CHUNK):
                batch_rows = rows[start : start + MESH_CHUNK]
                rotations, identity, trans = self._unpack_side(parameters, batch_rows, side)
                verts = self.forward_side(side, rotations, identity, trans, fk_only=False).vertices
                result[batch_rows, side] = verts.cpu().numpy()
        return result

    def _palm_init(self, side: int, target: torch.Tensor, is_21: bool) -> torch.Tensor:
        """Initial wrist axis-angle [N, 3] aligning rest-pose palm joints onto target palm joints."""
        n = target.shape[0]
        pca = self.pose_pcas[side]
        with torch.no_grad():
            zero_wrist = torch.zeros(1, 3, device=self.device)
            zero_pca = torch.zeros(1, pca.num_components, device=self.device)
            zero_id = torch.zeros(1, self.num_shape_components, device=self.device)
            rest_rot = pca.decode(zero_wrist, zero_pca)
            rest_joints = self.forward_side(side, rest_rot, zero_id, fk_only=True).joints  # (1, 25, 3)
            rest_palm = rest_joints[:, self._palm25_idx]  # (1, 6, 3)
            palm_idx = list(MANO_PALM_21) if is_21 else list(SOMA_PALM_25)
            target_palm = target[:, palm_idx]
            rot = _kabsch(
                (rest_palm - rest_palm.mean(dim=1, keepdim=True)).expand(n, -1, -1),
                target_palm - target_palm.mean(dim=1, keepdim=True),
            )
            return _rotmat_to_axis_angle(rot)

    def _fit_side(
        self,
        side: int,
        joints_np: np.ndarray,
        iterations: int,
        n_pca: int,
        pose_prior: float,
        shape_prior: float,
        lr: float,
    ) -> dict[str, np.ndarray]:
        """Fit native SOMA parameters (wrist orient, PCA pose, 20-D identity, cam_trans) to one side's joints."""
        n, num_joints, _ = joints_np.shape
        is_21 = num_joints == 21
        pca = self.pose_pcas[side]
        k_pca = min(n_pca, pca.num_components)

        go_out = np.empty((n, 1, 3, 3), np.float32)
        hp_out = np.empty((n, 24, 3, 3), np.float32)
        pca_out = np.empty((n, k_pca), np.float32)
        id_out = np.empty((n, self.num_shape_components), np.float32)
        tr_out = np.empty((n, 3), np.float32)

        desc = f"Fitting SOMA-X ({SIDES[side]}, {self.lod}) to {num_joints}-joint predictions"
        with tf32(False):
            for start in range(0, n, FIT_CHUNK):
                stop = min(start + FIT_CHUNK, n)
                target = torch.as_tensor(joints_np[start:stop], dtype=torch.float32, device=self.device)
                m = target.shape[0]
                target_centered = (target - target.mean(dim=1, keepdim=True)) * 1000.0  # mm

                wrist_aa = self._palm_init(side, target, is_21).clone().detach().requires_grad_(True)
                pca_coeffs = torch.zeros(m, k_pca, device=self.device, requires_grad=True)
                identity = torch.zeros(m, self.num_shape_components, device=self.device, requires_grad=True)

                optimizer = torch.optim.Adam(
                    [
                        {"params": [wrist_aa], "lr": lr},
                        {"params": [pca_coeffs], "lr": lr},
                        {"params": [identity], "lr": lr * 0.5},
                    ]
                )
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, iterations), eta_min=lr * 0.05)

                with torch.enable_grad():
                    for _ in tqdm(range(iterations), desc=desc, unit="step", leave=False):
                        optimizer.zero_grad(set_to_none=True)
                        rotmats = pca.decode(wrist_aa, pca_coeffs)
                        pred = self.forward_side(side, rotmats, identity, fk_only=True).joints
                        if is_21:
                            pred = pred[:, self._to_mano21_idx]
                        pred_centered = (pred - pred.mean(dim=1, keepdim=True)) * 1000.0
                        data_loss = (pred_centered - target_centered).square().mean()
                        reg_loss = pose_prior * pca_coeffs.square().mean() + shape_prior * identity.square().mean()
                        (data_loss + reg_loss).backward()
                        optimizer.step()
                        scheduler.step()

                with torch.no_grad():
                    rotmats = pca.decode(wrist_aa, pca_coeffs)
                    pred = self.forward_side(side, rotmats, identity, fk_only=True).joints
                    if is_21:
                        pred = pred[:, self._to_mano21_idx]
                    trans = target.mean(dim=1) - pred.mean(dim=1)

                    go_out[start:stop] = rotmats[:, :1].cpu().numpy()
                    hp_out[start:stop] = rotmats[:, 1:].cpu().numpy()
                    pca_out[start:stop] = pca_coeffs.cpu().numpy()
                    id_out[start:stop] = identity.cpu().numpy()
                    tr_out[start:stop] = trans.cpu().numpy()

        return dict(global_orient=go_out, hand_pose=hp_out, pca_pose=pca_out, identity=id_out, cam_trans=tr_out)

    def joint2soma(
        self,
        joints3d: np.ndarray,
        valid: np.ndarray,
        iterations: int = 120,
        n_pca: int = 32,
        pose_prior: float = 0.5,
        shape_prior: float = 0.25,
        lr: float = 0.05,
    ) -> dict:
        """Fit native SOMA-X hand parameters to camera-space joints `[T, 2, 21|25, 3]` where `valid`.

        Optimizes inside the 32-D bind-relative articulation PCA space so 21-joint observations
        (which omit the 4 non-thumb metacarpals) remain well-conditioned without palm drift.
        """
        joints3d = np.asarray(joints3d, np.float32)
        if joints3d.ndim != 4 or joints3d.shape[1] != 2 or joints3d.shape[2] not in (21, 25) or joints3d.shape[3] != 3:
            raise ValueError(f"Expected joints3d shape [T, 2, 21|25, 3], got {joints3d.shape}")
        valid = np.asarray(valid, bool) & np.isfinite(joints3d).all((-1, -2))
        t = len(joints3d)
        k_pca = min(n_pca, self.pose_pcas[0].num_components)

        result = dict(
            global_orient=np.full((t, 2, 1, 3, 3), np.nan, np.float32),
            hand_pose=np.full((t, 2, 24, 3, 3), np.nan, np.float32),
            pca_pose=np.full((t, 2, k_pca), np.nan, np.float32),
            identity=np.full((t, 2, self.num_shape_components), np.nan, np.float32),
            cam_trans=np.full((t, 2, 3), np.nan, np.float32),
            valid=valid,
            lod=self.lod,
        )
        for side in (0, 1):
            rows = np.flatnonzero(valid[:, side])
            if len(rows):
                fitted = self._fit_side(side, joints3d[rows, side], iterations, k_pca, pose_prior, shape_prior, lr)
                for key, value in fitted.items():
                    result[key][rows, side] = value
        return result
