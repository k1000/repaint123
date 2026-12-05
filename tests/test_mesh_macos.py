import io
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import portable_raster as dr
from mesh import Mesh
from mesh_renderer import Renderer


def triangle(device="cpu", dtype=torch.float32):
    vertices = torch.tensor([[[-0.8, -0.8, 0., 1.], [0.8, -0.8, 0., 1.], [0., 0.8, 0., 1.]]], device=device, dtype=dtype)
    faces = torch.tensor([[0, 1, 2]], device=device, dtype=torch.int32)
    return vertices, faces


def mesh_fixture(device="cpu"):
    vertices, faces = triangle(device)
    normals = vertices.new_tensor([[0., 0., 1.]]).repeat(3, 1)
    return Mesh(v=vertices[0, :, :3], f=faces, vn=normals, fn=faces,
                vt=vertices.new_tensor([[0., 0.], [1., 0.], [0.5, 1.]]), ft=faces,
                albedo=vertices.new_full((4, 4, 3), 0.4), device=torch.device(device))


class RasterTests(unittest.TestCase):
    def test_triangle_center_and_background(self):
        vertices, faces = triangle()
        rast, _ = dr.rasterize(None, vertices, faces, (9, 9))
        self.assertEqual(rast.shape, (1, 9, 9, 4))
        torch.testing.assert_close(rast[0, 4, 4], torch.tensor([0.25, 0.25, 0., 1.]))
        self.assertEqual(rast[0, 8, 0, 3].item(), 0)
        colour, _ = dr.interpolate(torch.eye(3)[None], rast, faces)
        torch.testing.assert_close(colour[0, 4, 4], torch.tensor([0.25, 0.25, 0.5]))
        torch.testing.assert_close(colour[0, 8, 0], torch.zeros(3))

    def test_depth_and_winding(self):
        vertices, faces = triangle()
        near = vertices.clone()
        near[:, :, 2] = -0.5
        vertices = torch.cat([vertices, near], 1)
        faces = torch.tensor([[0, 1, 2], [5, 4, 3]], dtype=torch.int32)
        rast, _ = dr.rasterize(None, vertices, faces, (9, 9))
        self.assertEqual(rast[0, 4, 4, 3].item(), 2)
        self.assertAlmostEqual(rast[0, 4, 4, 2].item(), -0.5)

    def test_perspective_correct_interpolation(self):
        vertices, faces = triangle(dtype=torch.float64)
        vertices[:, 2] *= 2
        rast, _ = dr.rasterize(None, vertices, faces, (9, 9))
        torch.testing.assert_close(rast[0, 4, 4, :2], torch.tensor([1/3, 1/3], dtype=torch.float64))

    def test_empty_and_fully_clipped_backward(self):
        for empty in [False, True]:
            vertices, faces = triangle()
            vertices[:, :, 2] = 2
            vertices.requires_grad_()
            faces = faces[:0] if empty else faces
            rast, _ = dr.rasterize(None, vertices, faces, (9, 9))
            self.assertEqual(rast.count_nonzero().item(), 0)
            rast.sum().backward()
            torch.testing.assert_close(vertices.grad, torch.zeros_like(vertices))

    def test_eye_plane_crossing_fails_explicitly(self):
        vertices, faces = triangle()
        vertices[0, 0, 3] = -1
        with self.assertRaisesRegex(ValueError, "eye plane"):
            dr.rasterize(None, vertices, faces, (9, 9))

    def test_geometry_gradients_match_numerical_check_inside_triangle(self):
        vertices, faces = triangle(dtype=torch.float64)
        vertices.requires_grad_()
        def render(v):
            rast, _ = dr.rasterize(None, v, faces, (9, 9))
            return rast[:, 4:5, 4:5, :3]
        self.assertTrue(torch.autograd.gradcheck(render, (vertices,), eps=1e-5, atol=1e-4))

    def test_zero_padded_reprojection_matches_torch_cpu_for_strided_input(self):
        axes = (torch.arange(16)+0.5)*2/16-1
        yy, xx = torch.meshgrid(axes, axes, indexing="ij")
        image = torch.stack([-xx, yy, torch.zeros_like(xx)], -1).permute(2, 0, 1)[None]
        grid = torch.stack([xx*1.3, yy*1.3], -1)[None]
        for mode in ["bilinear", "nearest"]:
            expected = torch.nn.functional.grid_sample(image, grid, mode=mode, padding_mode="zeros", align_corners=False)
            for device in ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []):
                for contiguous in [False, True]:
                    value = image.to(device)
                    value = value.contiguous() if contiguous else value
                    actual = dr.sample_grid_zero(value, grid.to(device), mode)
                    torch.testing.assert_close(actual.cpu(), expected, atol=1e-6, rtol=1e-5)

    def test_texture_linear_sampling_and_repeat(self):
        tex = torch.tensor([[[[1., 0., 0.], [0., 1., 0.]], [[0., 0., 1.], [1., 1., 1.]]]], requires_grad=True)
        uv = torch.tensor([[[[0.5, 0.5], [1.5, 1.5]]]], requires_grad=True)
        value = dr.texture(tex, uv, filter_mode="linear")
        torch.testing.assert_close(value, torch.full((1, 1, 2, 3), 0.5))
        value.sum().backward()
        self.assertIsNotNone(uv.grad)
        self.assertTrue(torch.isfinite(tex.grad).all())

    def test_tiles_and_face_chunks_agree(self):
        vertices, faces = triangle()
        count = 70
        vertices = vertices.repeat(1, count, 1)
        faces = torch.arange(count * 3, dtype=torch.int32).reshape(-1, 3)
        vertices[0, :, 2] = torch.linspace(0.9, -0.9, count).repeat_interleave(3)
        small, _ = dr.rasterize(None, vertices, faces, (17, 17), tile_size=4)
        big, _ = dr.rasterize(None, vertices, faces, (17, 17), tile_size=32)
        torch.testing.assert_close(small, big)

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires Apple Metal")
    def test_mps_forward_backward_matches_cpu(self):
        cpu, faces = triangle()
        cpu.requires_grad_()
        mps = cpu.detach().to("mps").requires_grad_()
        a, _ = dr.rasterize(None, cpu, faces, (17, 17))
        b, _ = dr.rasterize(None, mps, faces.to("mps"), (17, 17))
        torch.testing.assert_close(a, b.cpu(), atol=1e-5, rtol=1e-5)
        a[:, 8, 8, :3].square().sum().backward()
        b[:, 8, 8, :3].square().sum().backward()
        torch.testing.assert_close(cpu.grad, mps.grad.cpu(), atol=1e-4, rtol=1e-4)


class MeshIntegrationTests(unittest.TestCase):
    def test_existing_renderer_texture_training_cpu_and_mps(self):
        devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                opt = SimpleNamespace(train_geo=False, texture_lr=0.3, geom_lr=0.001,
                                      force_cuda_rast=False, gui=False, mesh=None)
                renderer = Renderer(opt, mesh=mesh_fixture(device), device=device)
                optimizer = torch.optim.Adam(renderer.get_params())
                loss_values = []
                for _ in range(10):
                    optimizer.zero_grad()
                    out = renderer.render(np.eye(4), np.eye(4), 16, 16, ssaa=2)
                    loss = (out["image"] - 0.8).square().mean()
                    loss_values.append(loss.item())
                    loss.backward()
                    optimizer.step()
                self.assertLess(loss_values[-1], loss_values[0])
                self.assertTrue(torch.isfinite(renderer.raw_albedo.grad).all().item())
                self.assertNotIn("nvdiffrast.torch", sys.modules)

    def test_geometry_gradients_through_existing_renderer(self):
        devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                mesh = mesh_fixture(device)
                mesh.albedo[1:, :2] = 0.8
                opt = SimpleNamespace(train_geo=True, texture_lr=0.3, geom_lr=0.001,
                                      force_cuda_rast=False, gui=False, mesh=None)
                renderer = Renderer(opt, mesh=mesh, device=device)
                out = renderer.render(np.eye(4), np.eye(4), 16, 16)
                out["image"].square().sum().backward()
                self.assertIsNotNone(renderer.v_offsets.grad)
                self.assertTrue(torch.isfinite(renderer.v_offsets.grad).all().item())
                self.assertGreater(renderer.v_offsets.grad.abs().sum().item(), 0)

    def test_self_contained_glb_with_png_normals_and_uv_seams(self):
        mesh = mesh_fixture()
        mesh.f = torch.tensor([[0, 1, 2], [0, 2, 1]], dtype=torch.int32)
        mesh.fn = mesh.f.clone()
        mesh.vt = torch.cat([mesh.vt, torch.tensor([[0.2, 0.2]])])
        mesh.ft = torch.tensor([[0, 1, 2], [3, 2, 1]], dtype=torch.int32)
        mesh.albedo[0, 0] = torch.tensor([1., 0., 0.])
        original_vertices = mesh.v.clone()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "test.glb"
            mesh.write(str(path))
            blob = path.read_bytes()
        magic, version, length = struct.unpack_from("<4sII", blob)
        self.assertEqual((magic, version, length), (b"glTF", 2, len(blob)))
        size, kind = struct.unpack_from("<I4s", blob, 12)
        self.assertEqual(kind, b"JSON")
        doc = json.loads(blob[20:20+size])
        offset = 20 + size
        binary_size, binary_kind = struct.unpack_from("<I4s", blob, offset)
        self.assertEqual(binary_kind, b"BIN\x00")
        binary = blob[offset+8:offset+8+binary_size]
        self.assertEqual(len(doc["buffers"]), 1)
        self.assertNotIn("uri", doc["buffers"][0])
        self.assertTrue(all("uri" not in item for item in doc["images"]))
        primitive = doc["meshes"][0]["primitives"][0]
        self.assertIn("NORMAL", primitive["attributes"])
        position = doc["accessors"][primitive["attributes"]["POSITION"]]
        self.assertEqual(position["count"], 4)
        self.assertTrue(all(view.get("byteOffset", 0) % 4 == 0 for view in doc["bufferViews"]))
        for view in doc["bufferViews"]:
            self.assertLessEqual(view.get("byteOffset", 0) + view["byteLength"], len(binary))
        view = doc["bufferViews"][doc["images"][0]["bufferView"]]
        png = binary[view["byteOffset"]:view["byteOffset"]+view["byteLength"]]
        image = Image.open(io.BytesIO(png))
        self.assertEqual(image.getpixel((0, 0)), (255, 0, 0))
        torch.testing.assert_close(mesh.v, original_vertices)

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires Apple Metal")
    def test_glb_export_accepts_mps_tensors(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "metal.glb"
            mesh_fixture("mps").write(str(path))
            self.assertGreater(path.stat().st_size, 100)


if __name__ == "__main__":
    unittest.main()
