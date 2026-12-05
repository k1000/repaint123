import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grid_put import mipmap_linear_grid_put_2d
from runtime import DeviceTimer, load_options

ROOT = Path(__file__).resolve().parents[1]


class HeadlessTests(unittest.TestCase):
    def test_json_options_and_space_containing_overrides(self):
        options = load_options(ROOT / "configs/image-macos.json", ["device=cpu", "input=/Volumes/T5 EVO/test.png", "iters=1", "gui=false"])
        self.assertEqual(options.input, "/Volumes/T5 EVO/test.png")
        self.assertEqual(options.iters, 1)
        self.assertFalse(options.gui)
        with self.assertRaises(ValueError):
            load_options(ROOT / "configs/image-macos.json", ["typo=1"])

    def test_cpu_timer_does_not_call_cuda(self):
        with patch("torch.cuda.synchronize", side_effect=AssertionError("CUDA called")):
            self.assertGreaterEqual(DeviceTimer(torch.device("cpu")).elapsed_ms(), 0)

    def test_original_trainer_headless_cpu_and_mps_without_gui_packages(self):
        from main import GUI
        devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
        for device in devices:
            with self.subTest(device=device), tempfile.TemporaryDirectory() as temp:
                pixels = np.zeros((16, 16, 4), dtype=np.uint8)
                pixels[4:12, 4:12] = [255, 0, 0, 255]
                path = Path(temp)/"fixture_rgba.png"
                Image.fromarray(pixels).save(path)
                options = load_options(ROOT/"configs/image-macos.json", [])
                options.device = device
                options.input = str(path)
                options.num_pts = 12
                options.iters = 1
                options.H = options.W = options.ref_size = 16
                options.render_resolutions = [8, 8, 8]
                options.lambda_zero123 = 0
                trainer = GUI(options)
                self.assertEqual(trainer.input_img[8, 8].tolist(), [1., 0., 0.])
                with patch.object(trainer, "save_model") as save:
                    trainer.train(1)
                    self.assertEqual(save.call_count, 2)
                trainer.test_step()
                self.assertTrue(np.isfinite(trainer.buffer_image).all())
                self.assertEqual(trainer.renderer.gaussians.get_xyz.device.type, device)
                self.assertNotIn("dearpygui.dearpygui", sys.modules)
                self.assertNotIn("rembg", sys.modules)

    def test_texture_splat_conserves_weights_values_and_gradients(self):
        devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                coords = torch.tensor([[-1., -1.], [1., 1.], [0., 0.]], device=device)
                values = torch.tensor([[1., 0, 0], [0, 1., 0], [0, 0, 1.]], device=device, requires_grad=True)
                result, count = mipmap_linear_grid_put_2d(8, 8, coords, values, min_resolution=16, return_count=True)
                torch.testing.assert_close(result.sum((0, 1)), torch.ones(3, device=device))
                torch.testing.assert_close(count.sum(), torch.tensor(3., device=device))
                result.sum().backward()
                torch.testing.assert_close(values.grad, torch.ones_like(values))

    def test_mipmap_fills_only_missing_texels(self):
        coords = torch.tensor([[0.1, 0.1]])
        values = torch.tensor([[0.3, 0.6, 0.9]])
        fine, fine_count = mipmap_linear_grid_put_2d(16, 16, coords, values, min_resolution=32, return_count=True)
        mixed, mixed_count = mipmap_linear_grid_put_2d(16, 16, coords, values, min_resolution=2, return_count=True)
        mask = fine_count[..., 0] > 0
        torch.testing.assert_close(fine[mask], mixed[mask])
        self.assertGreater(mixed_count.count_nonzero(), fine_count.count_nonzero())


@unittest.skipUnless(importlib.util.find_spec("diffusers") and importlib.util.find_spec("torchvision"), "optional guidance dependencies not installed")
class GuidanceLoaderTests(unittest.TestCase):
    def test_safetensors_local_camera_class_and_frozen_weights(self):
        from guidance.zero123_utils import Zero123
        from diffusers import DDIMScheduler
        modules = [torch.nn.Linear(1, 1) for _ in range(4)]
        pipe = SimpleNamespace(image_encoder=modules[0], vae=modules[1], unet=modules[2],
                               clip_camera_projection=modules[3], scheduler=DDIMScheduler(),
                               set_progress_bar_config=lambda **kwargs: None)
        pipe.to = lambda device: pipe
        with patch("guidance.zero123_utils.CLIPCameraProjection.from_pretrained", return_value=modules[3]) as camera, patch("guidance.zero123_utils.Zero123Pipeline.from_pretrained", return_value=pipe) as loader:
            guidance = Zero123("cpu", model_path="/model/local", local_files_only=True)
        self.assertEqual(guidance.dtype, torch.float32)
        self.assertTrue(camera.call_args.kwargs["use_safetensors"])
        self.assertTrue(loader.call_args.kwargs["local_files_only"])
        self.assertIs(loader.call_args.kwargs["clip_camera_projection"], modules[3])
        self.assertNotIn("custom_pipeline", loader.call_args.kwargs)
        self.assertTrue(all(not parameter.requires_grad for module in modules for parameter in module.parameters()))


if __name__ == "__main__":
    unittest.main()
