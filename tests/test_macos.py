import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runtime import get_device
from portable_gaussian import GaussianRasterizationSettings, GaussianRasterizer


def settings(device="cpu", dtype=torch.float32, size=17):
    view = torch.eye(4, device=device, dtype=dtype)
    projection = torch.zeros((4, 4), device=device, dtype=dtype)
    projection[0, 0] = projection[1, 1] = 1
    projection[2, 2] = 1
    projection[3, 2] = -0.01
    projection[2, 3] = 1
    return GaussianRasterizationSettings(
        image_height=size, image_width=size, tanfovx=1, tanfovy=1,
        bg=torch.ones(3, device=device, dtype=dtype), scale_modifier=1,
        viewmatrix=view, projmatrix=projection, sh_degree=0,
        campos=torch.zeros(3, device=device, dtype=dtype),
        prefiltered=False, debug=False,
    )


def scene(device="cpu", dtype=torch.float32):
    return dict(
        means3D=torch.tensor([[0.05, 0.03, 2.0]], device=device, dtype=dtype),
        means2D=torch.zeros((1, 3), device=device, dtype=dtype, requires_grad=True),
        colors_precomp=torch.tensor([[0.8, 0.2, 0.1]], device=device, dtype=dtype),
        opacities=torch.tensor([[0.7]], device=device, dtype=dtype),
        scales=torch.tensor([[0.18, 0.12, 0.1]], device=device, dtype=dtype),
        rotations=torch.tensor([[1., 0, 0, 0]], device=device, dtype=dtype),
    )


class DeviceTests(unittest.TestCase):
    def test_explicit_cpu(self):
        self.assertEqual(get_device("cpu"), torch.device("cpu"))

    def test_auto_prefers_cuda_then_mps_then_cpu(self):
        for cuda, mps, expected in [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")]:
            with self.subTest(expected=expected), patch("torch.cuda.is_available", return_value=cuda), patch("torch.backends.mps.is_available", return_value=mps):
                self.assertEqual(get_device("auto").type, expected)

    def test_unavailable_explicit_accelerator_is_an_error(self):
        with patch("torch.backends.mps.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "MPS"):
                get_device("mps")
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                get_device("cuda")

    def test_environment_override(self):
        with patch.dict("os.environ", {"REPAINT_DEVICE": "cpu"}):
            self.assertEqual(get_device().type, "cpu")

    def test_invalid_device(self):
        with self.assertRaises(ValueError):
            get_device("metal")


class GaussianTests(unittest.TestCase):
    def test_single_splat_analytic_center(self):
        args = scene()
        args["means3D"] = torch.tensor([[0., 0., 2.]])
        image, radii, depth, alpha = GaussianRasterizer(settings())(**args)
        self.assertEqual(image.shape, (3, 17, 17))
        self.assertEqual(alpha.shape, (1, 17, 17))
        self.assertGreater(radii.item(), 0)
        torch.testing.assert_close(alpha[0, 8, 8], torch.tensor(0.7))
        torch.testing.assert_close(image[:, 8, 8], torch.tensor([0.86, 0.44, 0.37]))
        torch.testing.assert_close(depth[0, 8, 8], torch.tensor(1.4))

    def test_front_to_back_compositing_is_depth_sorted(self):
        args = scene()
        args.update(
            means3D=torch.tensor([[0., 0., 3.], [0., 0., 2.]]),
            means2D=torch.zeros((2, 3), requires_grad=True),
            colors_precomp=torch.tensor([[0., 0., 1.], [1., 0., 0.]]),
            opacities=torch.tensor([[0.5], [0.5]]),
            scales=torch.ones((2, 3)) * 0.15,
            rotations=torch.tensor([[1., 0, 0, 0], [1., 0, 0, 0]]),
        )
        image, _, depth, alpha = GaussianRasterizer(settings())(**args)
        torch.testing.assert_close(image[:, 8, 8], torch.tensor([0.75, 0.25, 0.5]))
        torch.testing.assert_close(alpha[0, 8, 8], torch.tensor(0.75))
        torch.testing.assert_close(depth[0, 8, 8], torch.tensor(1.75))

    def test_empty_and_behind_camera(self):
        for empty in [False, True]:
            args = scene()
            args["means3D"][0, 2] = -2
            if empty:
                args = {k: v[:0] for k, v in args.items()}
            image, radii, depth, alpha = GaussianRasterizer(settings())(**args)
            torch.testing.assert_close(image, torch.ones_like(image))
            self.assertEqual(radii.count_nonzero().item(), 0)
            self.assertEqual(alpha.count_nonzero().item(), 0)
            self.assertEqual(depth.count_nonzero().item(), 0)

    def test_culled_backward_returns_zero_gradients(self):
        for empty in [False, True]:
            args = scene()
            args["means3D"][0, 2] = -2
            args = {k: (v[:0] if empty else v).detach().requires_grad_() for k, v in args.items()}
            image, _, depth, alpha = GaussianRasterizer(settings())(**args)
            (image.sum() + depth.sum() + alpha.sum()).backward()
            for k, v in args.items():
                self.assertIsNotNone(v.grad, k)
                torch.testing.assert_close(v.grad, torch.zeros_like(v))

    def test_invalid_clip_w_is_culled(self):
        config = settings()
        config.projmatrix = -config.projmatrix
        image, radii, _, alpha = GaussianRasterizer(config)(**scene())
        self.assertEqual(radii.count_nonzero().item(), 0)
        self.assertEqual(alpha.count_nonzero().item(), 0)
        torch.testing.assert_close(image, torch.ones_like(image))

    def test_high_opacity_tile_support_does_not_drop_visible_tails(self):
        torch.manual_seed(2)
        args = scene()
        args["means3D"][0, :2] = torch.randn(2) * 0.6
        args["scales"] = torch.rand(1, 3) * 0.7 + 0.05
        args["opacities"][:] = 0.99
        small = GaussianRasterizer(settings(size=33), tile_size=4)(**args)
        large = GaussianRasterizer(settings(size=33), tile_size=64)(**args)
        for a, b in zip(small, large):
            torch.testing.assert_close(a, b)

    def test_many_splats_chunk_boundary_and_tiles(self):
        args = scene()
        count = 130
        args = {k: v.detach().repeat(count, 1) for k, v in args.items()}
        args["means3D"][:, 0] = torch.linspace(-1, 1, count)
        args["means3D"][:, 2] = torch.linspace(1.7, 2.3, count)
        args["opacities"][:] = 0.1
        args["rotations"][:] = torch.tensor([0.9238795, 0, 0, 0.3826834])
        small = GaussianRasterizer(settings(), tile_size=4)(**args)
        large = GaussianRasterizer(settings(), tile_size=32)(**args)
        for a, b in zip(small, large):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)

    def test_precomputed_covariance_matches_scale_rotation(self):
        args = scene()
        expected = GaussianRasterizer(settings())(**args)
        scales = args.pop("scales")
        args.pop("rotations")
        args["cov3D_precomp"] = torch.tensor([[scales[0, 0]**2, 0, 0, scales[0, 1]**2, 0, scales[0, 2]**2]])
        actual = GaussianRasterizer(settings())(**args)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b)

    def test_zero_degree_sh_matches_rgb(self):
        args = scene()
        expected = GaussianRasterizer(settings())(**args)[0]
        color = args.pop("colors_precomp")
        args["shs"] = ((color - 0.5) / 0.28209479177387814).unsqueeze(1)
        actual = GaussianRasterizer(settings())(**args)[0]
        torch.testing.assert_close(actual, expected)

    def test_gradients_match_finite_differences(self):
        args = scene(dtype=torch.float64)
        keys = ["means3D", "means2D", "colors_precomp", "opacities", "scales", "rotations"]
        tensors = tuple(args[k].detach().requires_grad_() for k in keys)
        renderer = GaussianRasterizer(settings(dtype=torch.float64, size=5))
        def render(*values):
            return renderer(**dict(zip(keys, values)))[0]
        self.assertTrue(torch.autograd.gradcheck(render, tensors, eps=1e-5, atol=1e-4))

    def test_tile_sizes_agree(self):
        args = scene()
        small = GaussianRasterizer(settings(), tile_size=4)(**args)
        large = GaussianRasterizer(settings(), tile_size=32)(**args)
        for a, b in zip(small, large):
            torch.testing.assert_close(a, b)

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires Apple Metal")
    def test_mps_forward_backward_matches_cpu(self):
        cpu_args = scene()
        mps_args = {k: v.detach().to("mps").requires_grad_(True) for k, v in cpu_args.items()}
        cpu_args = {k: v.detach().requires_grad_(True) for k, v in cpu_args.items()}
        cpu = GaussianRasterizer(settings())(**cpu_args)
        mps = GaussianRasterizer(settings("mps"))(**mps_args)
        for a, b in zip(cpu, mps):
            torch.testing.assert_close(a, b.cpu(), atol=2e-5, rtol=2e-4)
        cpu[0].square().sum().backward()
        mps[0].square().sum().backward()
        for k in cpu_args:
            self.assertIsNotNone(mps_args[k].grad, k)
            self.assertTrue(torch.isfinite(mps_args[k].grad).all().item(), k)
            torch.testing.assert_close(cpu_args[k].grad, mps_args[k].grad.cpu(), atol=2e-3, rtol=2e-3)


class IntegrationTests(unittest.TestCase):
    def test_gaussian_renderer_import_does_not_require_cuda_extensions(self):
        from gs_renderer import Renderer, MiniCam
        renderer = Renderer(sh_degree=0, device="cpu")
        renderer.initialize(num_pts=8)
        pose = np.eye(4, dtype=np.float32)
        pose[2, 3] = 2
        cam = MiniCam(pose, 16, 16, math.pi / 2, math.pi / 2, 0.01, 100, device="cpu")
        result = renderer.render(cam)
        result["image"].sum().backward()
        self.assertIsNotNone(result["viewspace_points"].grad)
        self.assertTrue(torch.isfinite(renderer.gaussians._xyz.grad).all())
        self.assertNotIn("diff_gaussian_rasterization", sys.modules)
        self.assertNotIn("simple_knn._C", sys.modules)

    def test_training_densification_and_pruning_on_each_device(self):
        from types import SimpleNamespace
        from gs_renderer import Renderer, MiniCam
        devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
        opt = SimpleNamespace(percent_dense=0.1, position_lr_init=0.001,
            position_lr_final=0.00002, position_lr_delay_mult=0.02,
            position_lr_max_steps=10, feature_lr=0.01, opacity_lr=0.05,
            scaling_lr=0.005, rotation_lr=0.005)
        for device in devices:
            with self.subTest(device=device):
                renderer = Renderer(sh_degree=0, device=device)
                renderer.initialize(num_pts=8)
                model = renderer.gaussians
                model.training_setup(opt)
                pose = np.eye(4, dtype=np.float32)
                pose[2, 3] = 2
                camera = MiniCam(pose, 16, 16, math.pi/2, math.pi/2, 0.01, 100, device=device)
                result = renderer.render(camera)
                result["image"].square().sum().backward()
                model.optimizer.step()
                model.add_densification_stats(result["viewspace_points"], result["visibility_filter"])
                model.reset_opacity()
                model.densify_and_split(torch.ones((8, 1), device=device), 0.1, 1)
                self.assertEqual(len(model.get_xyz), 16)
                model.densify_and_prune(1e9, 0.001, 1, None)
                model.prune(0.001, 1, None)
                self.assertEqual(len(model.get_xyz), 16)
                self.assertTrue(torch.isfinite(model.get_xyz).all().item())
                self.assertEqual(model.get_xyz.device.type, device)

    def test_nearest_three_neighbor_initialization(self):
        from portable_gaussian import nearest_neighbor_distance_squared
        points = torch.tensor([[0., 0, 0], [1., 0, 0], [3., 0, 0], [7., 0, 0]])
        actual = nearest_neighbor_distance_squared(points)
        torch.testing.assert_close(actual, torch.tensor([59/3, 41/3, 29/3, 101/3]))
        self.assertGreater(nearest_neighbor_distance_squared(points[:1]).item(), 0)

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires Apple Metal")
    def test_real_mps_model_can_optimize(self):
        from gs_renderer import Renderer, MiniCam
        torch.manual_seed(7)
        np.random.seed(7)
        renderer = Renderer(sh_degree=0, device="mps")
        renderer.initialize(num_pts=12)
        pose = np.eye(4, dtype=np.float32)
        pose[2, 3] = 2
        cam = MiniCam(pose, 16, 16, math.pi / 2, math.pi / 2, 0.01, 100, device="mps")
        optimizer = torch.optim.Adam([renderer.gaussians._features_dc], lr=0.15)
        losses = []
        for _ in range(10):
            renderer.gaussians._xyz.grad = None
            optimizer.zero_grad()
            result = renderer.render(cam)
            loss = result["image"][0].mean()
            losses.append(loss.item())
            loss.backward()
            optimizer.step()
        self.assertEqual(renderer.gaussians.get_xyz.device.type, "mps")
        self.assertTrue(all(math.isfinite(x) for x in losses))
        self.assertLess(losses[-1], losses[0] - 0.005)
        self.assertTrue(torch.isfinite(renderer.gaussians._xyz.grad).all().item())


if __name__ == "__main__":
    unittest.main()
