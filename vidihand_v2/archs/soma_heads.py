# SPDX-License-Identifier: Apache-2.0
"""Phase 1 SOMA-X parameter prediction head for ViDiHand2 (zero MANO dependency at inference).

Replaces MANO-coupled regression heads (`head_global_orient`, `head_hand_pose`, `head_betas_hand`,
and `ManoHeat`) with a lightweight temporal-convolutional head that predicts native SOMA-X parameters:
  - Wrist global orientation (6D -> 3x3 rotation matrix)
  - 32-D bind-relative articulation PCA coefficients + regularized 24-joint expmap residuals
  - Clip-consistent 20-D native SOMA hand identity coefficients
"""

import torch
import torch.nn as nn

from utils.soma_hand import SOMA_TO_MANO21, SomaHandModel
from vidihand_v2.archs.arch_utils import rot6d_to_rotmat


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
            j_out = j25[:, idx21] if subset == "21" else j25
            joints_sides.append(j_out)
            rots_sides.append(rotmats)
        return torch.stack(joints_sides, dim=1), torch.stack(rots_sides, dim=1)
