# SPDX-License-Identifier: Apache-2.0
"""Native SOMA-X parameter prediction heads for ViDiHand2 (zero MANO dependency at inference).

Provides two architectures:
  - `SomaM11Head` (recommended, M11-A): Lightweight MLP + 65-bin `SomaHeat` residual refiner
    predicting native 25-joint SOMA-X rotations and clip-pooled 20-D identity on top of frozen
    ViDiHand2 hand features (`1.66M` params, `6.4 MB`, exact `0.00000 mm` FK consistency).
  - `SomaParamHead` (legacy Phase-1): Temporal-convolutional SOMA-X parameter head.
"""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from utils.soma_hand import SOMA_TO_MANO21, SomaHandModel
from vidihand_v2.archs.arch_utils import rot6d_to_rotmat


def _rot6d_to_rotmat_rowmajor(d6: torch.Tensor) -> torch.Tensor:
    """Convert 6D continuous rotation `[..., 6]` to `[..., 3, 3]` SO(3) matrices (row-stacked basis)."""
    a1 = d6[..., :3]
    a2 = d6[..., 3:6]
    b1 = F.normalize(a1, dim=-1, eps=1e-6)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1, eps=1e-6)
    b3 = torch.linalg.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def _soma_mlp(dim: int, hidden: int, out: int, norm: bool = False) -> nn.Sequential:
    return nn.Sequential(*([nn.LayerNorm(dim)] if norm else []), nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, out))


class SomaHeat(nn.Module):
    """65-bin residual rotation + clip-pooled 20-D identity refiner for native SOMA-X 25-joint hands."""

    def __init__(
        self,
        hidden: int = 384,
        head_hidden: int = 192,
        bins: int = 65,
        rot_span: float = 0.5,
        id_span: float = 4.0,
        num_joints: int = 25,
        soma_identity_dim: int = 20,
    ):
        super().__init__()
        self.bins = bins
        self.rot_span = rot_span
        self.id_span = id_span
        self.num_joints = num_joints
        self.soma_identity_dim = soma_identity_dim

        self.rot = _soma_mlp(hidden, head_hidden, num_joints * 3 * bins, norm=True)
        self.identity = _soma_mlp(hidden, head_hidden, soma_identity_dim * bins, norm=True)
        nn.init.zeros_(self.rot[-1].weight)
        nn.init.zeros_(self.rot[-1].bias)
        nn.init.zeros_(self.identity[-1].weight)
        nn.init.zeros_(self.identity[-1].bias)

    def expect(self, p: torch.Tensor, span: float) -> torch.Tensor:
        mid = (self.bins - 1) // 2
        c = ((torch.arange(self.bins, device=p.device, dtype=torch.float64) - mid).to(p.dtype) * (span / mid))[mid + 1 :]
        return ((p[..., mid + 1 :] - p[..., :mid].flip(-1)) * c).sum(-1)

    @staticmethod
    def exp_minus_eye(v: torch.Tensor) -> torch.Tensor:
        th2 = (v * v).sum(-1)[..., None, None]
        small = th2 < 1e-6
        th = torch.where(small, torch.ones_like(th2), th2).sqrt()
        a = torch.where(small, 1.0 - th2 / 6.0, torch.sin(th) / th)
        b = torch.where(small, 0.5 - th2 / 24.0, (1.0 - torch.cos(th)) / torch.where(small, torch.ones_like(th2), th2))
        x, y, z = v.unbind(-1)
        o = torch.zeros_like(x)
        k = torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).reshape(*v.shape[:-1], 3, 3)
        return a * k + b * (v[..., :, None] * v[..., None, :] - th2 * torch.eye(3, device=v.device, dtype=v.dtype))

    def forward(
        self,
        hand_feat: torch.Tensor,
        shape_feat: torch.Tensor,
        shape_presence: torch.Tensor,
        rot_mats_coarse: torch.Tensor,
        id_coarse: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast("cuda", enabled=False):
            b, t = hand_feat.shape[0], hand_feat.shape[1]
            rot_p = self.rot(hand_feat.float()).reshape(b, t, 2, self.num_joints, 3, self.bins).softmax(-1)
            delta_e = self.exp_minus_eye(self.expect(rot_p, self.rot_span))
            rot_c = rot_mats_coarse.float()
            rot_ref = rot_c + rot_c @ delta_e

            logp = self.identity(shape_feat.float()).reshape(b, t, 2, self.soma_identity_dim, self.bins).log_softmax(-1)
            w = shape_presence.float().clamp(0.0, 1.0)
            post = (logp * w[..., None, None]).sum(dim=1) / w.sum(dim=1).clamp_min(1e-6)[..., None, None]
            id_ref = id_coarse.float() + self.expect(post.softmax(-1), self.id_span)
            return rot_ref, id_ref


class SomaM11Head(nn.Module):
    """M11-A native SOMA-X 25-joint parameter + 65-bin `SomaHeat` head (`1.66M` params).

    Maps per-frame ViDiHand2 `hand_feat` `[T, 2, 384]` and `exists_3d` `[T, 2]` to:
      - `rotmats`:  `[T, 2, 25, 3, 3]` refined absolute local rotations (`absolute_pose=True`)
      - `identity`: `[2, 20]` clip-consistent native SOMA-X hand identity coefficients
      - `joints25`: `[T, 2, 25, 3]` wrist-relative 25-joint SOMA-X skeleton (strict FP32 FK)
      - `joints21`: `[T, 2, 21, 3]` wrist-relative 21-joint subset in MANO-21 order
    """

    def __init__(
        self,
        hidden: int = 384,
        head_hidden: int = 192,
        soma_pca_dim: int = 32,
        soma_identity_dim: int = 20,
        res_expmap_scale: float = 0.45,
        id_span: float = 4.0,
        rot_span: float = 0.5,
        bins: int = 65,
    ):
        super().__init__()
        self.hidden = hidden
        self.head_hidden = head_hidden
        self.num_pca = soma_pca_dim
        self.num_identity = soma_identity_dim
        self.res_expmap_scale = res_expmap_scale

        self.head_wrist_6d = _soma_mlp(hidden, head_hidden, 6)
        nn.init.zeros_(self.head_wrist_6d[-1].weight)
        with torch.no_grad():
            self.head_wrist_6d[-1].bias.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))
        self.head_pca_32 = _soma_mlp(hidden, head_hidden, soma_pca_dim)
        nn.init.zeros_(self.head_pca_32[-1].weight)
        nn.init.zeros_(self.head_pca_32[-1].bias)
        self.head_res_expmap = _soma_mlp(hidden, head_hidden, 24 * 3)
        nn.init.zeros_(self.head_res_expmap[-1].weight)
        nn.init.zeros_(self.head_res_expmap[-1].bias)
        self.head_identity_20 = _soma_mlp(hidden, head_hidden, soma_identity_dim, norm=True)
        nn.init.zeros_(self.head_identity_20[-1].weight)
        nn.init.zeros_(self.head_identity_20[-1].bias)
        self.soma_heat = SomaHeat(
            hidden=hidden,
            head_hidden=head_hidden,
            bins=bins,
            rot_span=rot_span,
            id_span=id_span,
            num_joints=25,
            soma_identity_dim=soma_identity_dim,
        )

    def forward(
        self,
        hand_feat: torch.Tensor,
        shape_tokens: torch.Tensor | None,
        exists_3d: torch.Tensor,
        soma_model: SomaHandModel,
    ) -> dict[str, torch.Tensor]:
        unbatched = hand_feat.ndim == 3
        if unbatched:
            hand_feat = hand_feat.unsqueeze(0)
            exists_3d = exists_3d.unsqueeze(0)

        b, t = hand_feat.shape[:2]
        hf = hand_feat.float()
        w6 = self.head_wrist_6d(hf)
        pca = self.head_pca_32(hf)
        res = self.res_expmap_scale * torch.tanh(self.head_res_expmap(hf).reshape(b, t, 2, 24, 3))
        frame_id = self.head_identity_20(hf)

        wrist_mats = _rot6d_to_rotmat_rowmajor(w6)  # [B, T, 2, 3, 3]
        rot_sides = []
        for side in (0, 1):
            rot_s = soma_model.pose_pcas[side].decode(
                wrist_mats[:, :, side].reshape(b * t, 3, 3),
                pca[:, :, side].reshape(b * t, self.num_pca),
                residual_expmap=res[:, :, side].reshape(b * t, 24, 3),
                wrist_is_matrix=True,
            )
            rot_sides.append(rot_s.reshape(b, t, 25, 3, 3))
        rot_coarse = torch.stack(rot_sides, dim=2)  # [B, T, 2, 25, 3, 3]

        pres_w = exists_3d.float().clamp(0.0, 1.0).unsqueeze(-1)
        id_coarse = (frame_id * pres_w).sum(dim=1) / pres_w.sum(dim=1).clamp_min(1e-6)

        rot_ref, id_ref = self.soma_heat(hf, hf, exists_3d.float(), rot_coarse, id_coarse)

        j25_sides = []
        with torch.amp.autocast("cuda", enabled=False):
            for side in (0, 1):
                layer = soma_model.layers[side]
                layer.prepare_identity(id_ref[:, side].float(), repose_to_bind_pose=False)
                if t > 1:
                    bs = layer.batched_skinning
                    bs.bind_world_transforms = bs.bind_world_transforms.repeat_interleave(t, dim=0)
                    bs.local_translations = bs.local_translations.repeat_interleave(t, dim=0)
                j25 = layer.pose(
                    poses=rot_ref[:, :, side].reshape(b * t, 25, 3, 3).float(),
                    pose2rot=False,
                    apply_correctives=False,
                    absolute_pose=True,
                    global_translation=None,
                    fk_only=True,
                ).joints
                j25 = (j25 - j25[:, :1]).reshape(b, t, 25, 3)
                j25_sides.append(j25)

        joints25 = torch.stack(j25_sides, dim=2)  # [B, T, 2, 25, 3]
        joints21 = joints25.index_select(-2, soma_model._to_mano21_idx)  # [B, T, 2, 21, 3] in MANO-21 order

        out = dict(
            global_orient=rot_ref[:, :, :, :1],
            hand_pose=rot_ref[:, :, :, 1:],
            rotmats=rot_ref,
            pca_pose=pca,
            res_expmap=res,
            identity=id_ref,
            joints25=joints25,
            joints21=joints21,
        )
        if unbatched:
            out = {k: v.squeeze(0) for k, v in out.items()}
        return out


class _TemporalResBlock(nn.Module):
    def __init__(self, dim: int, kernel: int = 5):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv1 = nn.Conv1d(dim, dim, kernel, padding=kernel // 2)
        self.act = nn.GELU()
        self.conv2 = nn.Conv1d(dim, dim, kernel, padding=kernel // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        h = self.norm(x).transpose(1, 2)
        h = self.conv2(self.act(self.conv1(h))).transpose(1, 2)
        return x + h


def _mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(in_dim),
        nn.Linear(in_dim, hidden),
        nn.GELU(),
        nn.Linear(hidden, out_dim),
    )


class SomaParamHead(nn.Module):
    """Maps per-frame ViDiHand2 hand features `[T, 2, hidden]` to native SOMA-X parameters.

    Input shapes (single clip or batched):
      - `hand_feat`:    `[T, 2, D]` or `[B, T, 2, D]`
      - `shape_tokens`: `[T, 2, D]` or `[B, T, 2, D]`
      - `exists_3d`:    `[T, 2]`    or `[B, T, 2]`
    """

    def __init__(
        self,
        hidden: int = 384,
        head_hidden: int = 384,
        num_pca: int = 32,
        num_identity: int = 20,
        residual_scale: float = 0.25,
    ):
        super().__init__()
        self.hidden = hidden
        self.head_hidden = head_hidden
        self.num_pca = num_pca
        self.num_identity = num_identity
        self.residual_scale = residual_scale

        self.side_embed = nn.Parameter(torch.zeros(2, hidden))
        self.temporal = nn.Sequential(_TemporalResBlock(hidden, kernel=5), _TemporalResBlock(hidden, kernel=5))
        self.head_wrist = _mlp(hidden, head_hidden, 6)
        self.head_pca = _mlp(hidden, head_hidden, num_pca)
        self.head_res = _mlp(hidden, head_hidden, 24 * 3)
        self.head_identity = _mlp(hidden, head_hidden // 2, num_identity)

        # Start near neutral articulation residual so early training relies cleanly on the 32-D PCA prior.
        nn.init.zeros_(self.head_res[-1].weight)
        nn.init.zeros_(self.head_res[-1].bias)
        nn.init.zeros_(self.head_identity[-1].weight)
        nn.init.zeros_(self.head_identity[-1].bias)

    def forward(
        self,
        hand_feat: torch.Tensor,
        shape_tokens: torch.Tensor,
        exists_3d: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        unbatched = hand_feat.ndim == 3
        if unbatched:
            hand_feat = hand_feat.unsqueeze(0)
            shape_tokens = shape_tokens.unsqueeze(0)
            exists_3d = exists_3d.unsqueeze(0)

        b, t, s, d = hand_feat.shape
        x = hand_feat.float() + self.side_embed.view(1, 1, s, d)
        # Apply temporal conv independently per (batch, side) sequence: [B*2, T, D]
        x = self.temporal(x.permute(0, 2, 1, 3).reshape(b * s, t, d)).reshape(b, s, t, d).permute(0, 2, 1, 3).contiguous()

        wrist_mat = rot6d_to_rotmat(self.head_wrist(x).reshape(-1, 6)).reshape(b, t, s, 3, 3)
        pca_pose = self.head_pca(x)  # [B, T, 2, num_pca]
        res_expmap = self.residual_scale * torch.tanh(self.head_res(x).reshape(b, t, s, 24, 3))

        # Clip-consistent identity pooled over valid frames (matching ManoHeat's shape pooling).
        st = shape_tokens.float() + self.side_embed.view(1, 1, s, d)
        frame_id = self.head_identity(st)  # [B, T, 2, num_identity]
        w = exists_3d.float().clamp(0.0, 1.0).unsqueeze(-1)  # [B, T, 2, 1]
        identity = (frame_id * w).sum(dim=1) / w.sum(dim=1).clamp_min(1e-6)  # [B, 2, num_identity]

        out = dict(
            global_orient=wrist_mat,
            pca_pose=pca_pose,
            res_expmap=res_expmap,
            identity=identity,
        )
        if unbatched:
            out = {k: v.squeeze(0) for k, v in out.items()}
        return out

    def decode_rotations(self, soma_model: SomaHandModel, pred: dict[str, torch.Tensor], side: int) -> torch.Tensor:
        """Decode one side's wrist rotation + PCA + residual expmap to `[N, 25, 3, 3]` absolute local rotations."""
        wrist = pred["global_orient"][..., side, :, :].reshape(-1, 3, 3)
        pca = pred["pca_pose"][..., side, :].reshape(-1, self.num_pca)
        res = pred["res_expmap"][..., side, :, :].reshape(-1, 24, 3)
        return soma_model.pose_pcas[side].decode(wrist, pca, residual_expmap=res, wrist_is_matrix=True)

    def forward_kinematics(
        self,
        soma_model: SomaHandModel,
        pred: dict[str, torch.Tensor],
        subset: str = "21",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable wrist-relative FK for a single clip `[T, 2, ...]` -> `(rel_joints, rotmats)`.

        Runs `prepare_identity` once per side for the clip (fast + clip-consistent) and computes FK
        for all `T` frames in one batched call.
        """
        t = pred["global_orient"].shape[0]
        joints_sides = []
        rots_sides = []
        idx21 = soma_model._to_mano21_idx
        for side in (0, 1):
            rotmats = self.decode_rotations(soma_model, pred, side)  # [T, 25, 3, 3]
            identity = pred["identity"][side : side + 1]  # [1, K]
            layer = soma_model.layers[side]
            layer.prepare_identity(identity, repose_to_bind_pose=False)
            # Ensure BatchedSkinning bind_world_transforms matches T when fk_only=True.
            bt = layer._cached_bind_transforms_world
            rs = layer._cached_rest_shape
            if bt.shape[0] == 1 and t > 1:
                layer.batched_skinning.rebind(bt.expand(t, -1, -1, -1), rs.expand(t, -1, -1))
            j25 = layer.pose(
                rotmats,
                pose2rot=False,
                apply_correctives=False,
                absolute_pose=True,
                global_translation=None,
                fk_only=True,
            ).joints  # [T, 25, 3]
            j25 = j25 - j25[:, :1]
            j_out = j25[:, idx21] if subset == "21" else j25
            joints_sides.append(j_out)
            rots_sides.append(rotmats)
        return torch.stack(joints_sides, dim=1), torch.stack(rots_sides, dim=1)


def load_soma_head(path: str | Path, device: torch.device | str, hidden: int = 384) -> nn.Module:
    """Auto-detect and load either an M11-A `SomaM11Head` or legacy Phase-1 `SomaParamHead` checkpoint."""
    path = Path(path)
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        keys = set(f.keys())
    sd = load_file(str(path))
    if "soma_heat.rot.0.weight" in keys:
        head = SomaM11Head(
            hidden=hidden,
            head_hidden=int(sd["head_wrist_6d.0.weight"].shape[0]),
            soma_pca_dim=int(sd["head_pca_32.2.weight"].shape[0]),
            soma_identity_dim=int(sd["head_identity_20.3.weight"].shape[0]),
            res_expmap_scale=float(meta.get("res_expmap_scale", 0.45)),
            id_span=float(meta.get("id_span", 4.0)),
        ).to(device)
    else:
        head = SomaParamHead(hidden=hidden).to(device)
    head.load_state_dict(sd, strict=True)
    return head.eval().requires_grad_(False)
