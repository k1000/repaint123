import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camera_math import FoVPerspectiveCameras, look_at_view_transform
from runtime import load_options

ROOT = Path(__file__).resolve().parents[1]


class CameraTests(unittest.TestCase):
    def test_pytorch3d_row_vector_conventions(self):
        rotation, translation = look_at_view_transform(2, 0, 180)
        camera = FoVPerspectiveCameras(znear=0.1, zfar=100, device="cpu", R=rotation, T=translation, fov=90)
        world = torch.tensor([[0., 0, 0], [1., 1., 0]])
        torch.testing.assert_close(camera.transform_points(world), torch.tensor([[0., 0, 2.], [1., 1., 2.]]), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(camera.transform_points_ndc(world)[:, :2], torch.tensor([[0., 0], [0.5, 0.5]]), atol=1e-6, rtol=1e-6)

    def test_camera_centers_map_to_origin_and_target_to_depth(self):
        for azimuth in [0, 90, 180, 270]:
            rotation, translation = look_at_view_transform(2, 0, azimuth)
            camera = FoVPerspectiveCameras(znear=0.1, zfar=100, device="cpu", R=rotation, T=translation, fov=49.1)
            view = camera.transform_points(torch.zeros((2, 3, 3)))
            torch.testing.assert_close(view, torch.tensor([0., 0, 2.]).expand_as(view), atol=1e-6, rtol=1e-6)

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires Apple Metal")
    def test_mps_camera_matches_cpu(self):
        points = torch.tensor([[0.1, 0.2, 0.3], [0.4, -0.5, 0.2]])
        results = []
        for device in ["cpu", "mps"]:
            rotation, translation = look_at_view_transform(2, torch.tensor([15.], device=device), torch.tensor([65.], device=device))
            camera = FoVPerspectiveCameras(znear=0.1, zfar=100, device=device, R=rotation, T=translation, fov=49.1)
            results.append(camera.transform_points_ndc(points.to(device)).cpu())
        torch.testing.assert_close(*results, atol=1e-5, rtol=1e-5)


OPTIONAL = all(importlib.util.find_spec(name) for name in ["diffusers", "cv2", "trimesh", "einops"])


@unittest.skipUnless(OPTIONAL, "optional refinement dependencies not installed")
class RefinementTests(unittest.TestCase):
    def test_original_refinement_trainer_runs_headless_without_debugger(self):
        from main2 import GUI
        from test_mesh_macos import mesh_fixture
        for device in ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []):
            with self.subTest(device=device), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                mesh_fixture().write(str(root/"source.glb"))
                pixels = np.zeros((16, 16, 4), dtype=np.uint8)
                pixels[4:12, 4:12] = [255, 0, 0, 255]
                Image.fromarray(pixels).save(root/"input_rgba.png")
                opt = load_options(ROOT/"configs/refine-macos.json", [])
                opt.mesh = str(root/"source.glb")
                opt.input = str(root/"input_rgba.png")
                opt.outdir = temp
                opt.device = device
                opt.iterative = False
                opt.iters_refine = 1
                opt.H = opt.W = opt.ref_size = opt.refine_render_resolution = 16
                trainer = GUI(opt)
                trainer.train(1)
                trainer.test_step()
                self.assertTrue(np.isfinite(trainer.last_loss))
                self.assertTrue(np.isfinite(trainer.buffer_image).all())
                self.assertEqual((root/(opt.save_path+".glb")).read_bytes()[:4], b"glTF")
                self.assertNotIn("debugpy", sys.modules)
                self.assertNotIn("pytorch3d", sys.modules)

    def test_identity_depth_reprojection_has_no_false_occlusion(self):
        from types import SimpleNamespace
        from main2 import GUI
        from cam_utils import OrbitCamera
        for device in ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []):
            with self.subTest(device=device):
                trainer = GUI.__new__(GUI)
                trainer.gui = False
                trainer.device = torch.device(device)
                trainer.cam = OrbitCamera(16, 16, r=2, fovy=49.1)
                trainer.opt = SimpleNamespace(fovy=49.1, occlu_threshold=0.01)
                rotation, translation = look_at_view_transform(2, 0, 180)
                camera = FoVPerspectiveCameras(znear=0.01, zfar=100, device=device, R=rotation, T=translation, fov=49.1)
                depth = torch.full((16, 16, 1), 2., device=device)
                mask, grid, _, _ = trainer.get_occlu_mask(depth, depth, camera)
                self.assertFalse(mask.any().item())
                coordinates = (torch.arange(16, device=device)+0.5)*2/16-1
                yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
                torch.testing.assert_close(grid[0], torch.stack([xx, yy], -1), atol=1e-5, rtol=1e-5)

    def test_attention_cache_uses_scheduler_step_across_repaint_repeats(self):
        from types import SimpleNamespace
        from inpaint.view_generation.masactrl_utils2 import AttentionBase, regiter_attention_editor_diffusers
        class TinyUNet(torch.nn.Module):
            def forward(self, sample, timestep):
                return sample
        model = SimpleNamespace(unet=TinyUNet(), scheduler=SimpleNamespace(timesteps=torch.tensor([90, 60, 30, 0])))
        editor = AttentionBase()
        regiter_attention_editor_diffusers(model, editor)
        for timestep, expected in [(60, 1), (60, 1), (30, 2), (0, 3)]:
            model.unet(torch.ones(1), timestep)
            self.assertEqual(editor.cur_step, expected)
            editor.cur_step += 1
        replacement = AttentionBase()
        regiter_attention_editor_diffusers(model, replacement)
        self.assertEqual(len(model.unet._forward_pre_hooks), 1)
        model.unet(torch.ones(1), timestep=90)
        self.assertEqual(replacement.cur_step, 0)

    def test_ip_attention_ignores_poisoned_scratch_buffers(self):
        from types import SimpleNamespace
        from inpaint.view_generation.masactrl_utils2 import _ip_attention_probs
        for device in ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []):
            with self.subTest(device=device):
                query = torch.randn((4, 17, 8), device=device)
                key = torch.randn((4, 16, 8), device=device)
                poisoned = torch.full((4, 17, 16), float("inf"), device=device)
                expected = (torch.bmm(query.cpu(), key.cpu().transpose(-1, -2))*0.25).softmax(-1)
                attention = SimpleNamespace(scale=0.25, upcast_attention=False, upcast_softmax=False)
                with patch("torch.baddbmm", side_effect=AssertionError("unsafe scratch accumulator")):
                    actual = _ip_attention_probs(attention, query, key)
                self.assertTrue(torch.isfinite(actual).all().item())
                torch.testing.assert_close(actual.cpu(), expected, atol=1e-6, rtol=1e-5)
                self.assertTrue(torch.isinf(poisoned).all().item())

    def test_ddnm_operator_accepts_native_latent_sizes_and_half_precision(self):
        from inpaint.view_generation.ControlNetPipeline import Deblurring
        for device in ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []):
            for size in [8, 32]:
                with self.subTest(device=device, size=size):
                    operator = Deblurring(torch.full((9,), 1/9, device=device), 4, size, device)
                    latent = torch.randn((1, 4, size, size), device=device, dtype=torch.float16)
                    projected = operator.A(latent)
                    restored = operator.A_pinv(projected)
                    self.assertEqual(projected.shape, (1, 4*size*size))
                    self.assertEqual(restored.dtype, latent.dtype)
                    self.assertTrue(torch.isfinite(restored).all().item())
                    torch.testing.assert_close(operator.A(restored), projected, atol=0.005, rtol=0.02)

    def test_block_pooling_retains_numpy_min_mean_semantics(self):
        from inpaint.view_generation.mask_options import _block_reduce
        values = np.arange(256).reshape(16, 16)
        for operation in [np.min, np.mean]:
            expected = np.array([[operation(values[y:y+8, x:x+8]) for x in [0, 8]] for y in [0, 8]])
            np.testing.assert_equal(_block_reduce(values, operation), expected)


if __name__ == "__main__":
    unittest.main()
