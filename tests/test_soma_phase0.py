"""Phase 0 verification tests for SOMA-X hand topology mappings, PCA decoder, and dual-hand rendering.

Run on the GPU training/dev box with:
    python -m unittest tests/test_soma_phase0.py -v
"""

import tempfile
import unittest
from pathlib import Path


class TestSomaTopologyConstants(unittest.TestCase):
    def test_joint_mapping_consistency(self):
        # Verify SOMA-25 -> MANO-21 and OpenPose-21 mappings without requiring py-soma-x or torch.
        import ast

        src = Path(__file__).resolve().parents[1] / "utils" / "soma_hand.py"
        tree = ast.parse(src.read_text())
        consts = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name.startswith("SOMA_") or name == "MANO_PALM_21":
                    consts[name] = ast.literal_eval(node.value)

        parents = consts["SOMA_PARENTS_25"]
        self.assertEqual(len(parents), 25)
        self.assertEqual(parents[0], -1)
        for j, p in enumerate(parents[1:], 1):
            self.assertGreaterEqual(p, 0)
            self.assertLess(p, j)

        to_mano = consts["SOMA_TO_MANO21"]
        self.assertEqual(len(to_mano), 21)
        self.assertEqual(len(set(to_mano)), 21)
        # Every excluded joint must be one of the 4 non-thumb metacarpals (5, 10, 15, 20).
        excluded = set(range(25)) - set(to_mano)
        self.assertEqual(excluded, set(consts["SOMA_METACARPALS_25"]))

        # OpenPose-21 mapping must match ManoModel.openpose composed with SOMA_TO_MANO21.
        mano_openpose = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
        composed = tuple(to_mano[i] for i in mano_openpose)
        self.assertEqual(composed, consts["SOMA_TO_OPENPOSE21"])

        # Palm bases must agree between MANO-21 and SOMA-25.
        mapped_palm = tuple(to_mano[i] for i in consts["MANO_PALM_21"])
        self.assertEqual(mapped_palm, consts["SOMA_PALM_25"])


class TestSomaRuntime(unittest.TestCase):
    def test_pose_pca_decoder_with_synthetic_npz(self):
        try:
            import numpy as np
            import torch
            from utils.soma_hand import SomaPosePCA
        except ImportError:
            self.skipTest("torch/numpy not installed in this environment")

        eye25 = np.broadcast_to(np.eye(3, dtype=np.float32), (25, 3, 3)).copy()
        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "SOMAHand.npz"
            np.savez(
                npz_path,
                left_pose_mean=np.zeros((24, 3), dtype=np.float32),
                left_pose_components=np.zeros((32, 72), dtype=np.float32),
                left_pose_eigenvalues=np.ones((32,), dtype=np.float32),
                left_pose_reference_orient=eye25,
                left_pose_reference_orient_parent=eye25,
            )
            pca = SomaPosePCA(npz_path, "left", device="cpu")
            wrist = torch.zeros(2, 3, requires_grad=True)
            coeffs = torch.zeros(2, 32, requires_grad=True)
            rotmats = pca.decode(wrist, coeffs)
            self.assertEqual(tuple(rotmats.shape), (2, 25, 3, 3))
            self.assertTrue(torch.allclose(rotmats, torch.eye(3).expand(2, 25, 3, 3), atol=1e-6))
            rotmats.sum().backward()
            self.assertIsNotNone(wrist.grad)
            self.assertIsNotNone(coeffs.grad)

    def test_live_soma_hand_layer_smoke(self):
        try:
            import numpy as np
            import soma  # noqa: F401
            from utils.soma_hand import SomaHandModel
        except ImportError:
            self.skipTest("py-soma-x not installed in this environment")

        model = SomaHandModel(device="cpu", lod="low", mode="torch")
        self.assertEqual(len(model.faces), 2)
        self.assertEqual(model.num_shape_components, 20)
        dummy_params = dict(
            global_orient=np.broadcast_to(np.eye(3, dtype=np.float32), (2, 2, 1, 3, 3)).copy(),
            hand_pose=np.broadcast_to(np.eye(3, dtype=np.float32), (2, 2, 24, 3, 3)).copy(),
            identity=np.zeros((2, 2, model.num_shape_components), dtype=np.float32),
            cam_trans=np.array([[[0.0, 0.0, 0.5], [0.1, 0.0, 0.5]]] * 2, dtype=np.float32),
            valid=np.ones((2, 2), dtype=bool),
            lod="low",
        )
        joints21 = model.soma2joint(dummy_params, subset="21")
        joints25 = model.soma2joint(dummy_params, subset="25")
        verts = model.soma2mesh(dummy_params)
        self.assertEqual(joints21.shape, (2, 2, 21, 3))
        self.assertEqual(joints25.shape, (2, 2, 25, 3))
        self.assertEqual(verts.shape[:2], (2, 2))
        self.assertEqual(verts.shape[3], 3)

    def test_m11a_head_shapes_and_zero_mano_import(self):
        try:
            import torch
            from utils.soma_hand import SomaHandModel
            from vidihand_v2.archs.soma_heads import SomaM11Head
        except ImportError:
            self.skipTest("torch or py-soma-x not installed in this environment")

        import soma  # noqa: F401

        soma_model = SomaHandModel(device="cpu", lod="low", mode="torch")
        head = SomaM11Head().eval()
        t = 5
        hf = torch.randn(t, 2, 384)
        ex3 = torch.ones(t, 2)
        with torch.no_grad():
            out = head(hf, hf, ex3, soma_model)
        self.assertEqual(tuple(out["joints25"].shape), (t, 2, 25, 3))
        self.assertEqual(tuple(out["joints21"].shape), (t, 2, 21, 3))
        self.assertEqual(tuple(out["rotmats"].shape), (t, 2, 25, 3, 3))
        self.assertEqual(tuple(out["identity"].shape), (2, 20))
        self.assertTrue(torch.isfinite(out["joints25"]).all())
        # Verify strict FK round-trip parity between SomaM11Head and SomaHandModel.soma2joint.
        params = dict(
            global_orient=out["global_orient"].cpu().numpy(),
            hand_pose=out["hand_pose"].cpu().numpy(),
            identity=out["identity"][None].expand(t, -1, -1).cpu().numpy(),
            cam_trans=torch.zeros(t, 2, 3).numpy(),
            valid=torch.ones(t, 2, dtype=torch.bool).numpy(),
        )
        j25_fk = torch.from_numpy(soma_model.soma2joint(params, subset="25"))
        max_err_mm = float((j25_fk - out["joints25"]).abs().max().item() * 1000.0)
        self.assertLess(max_err_mm, 1e-3)


if __name__ == "__main__":
    unittest.main()
