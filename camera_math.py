"""Pure-tensor subset of PyTorch3D camera conventions used by main2.py.

Single camera, square NDC viewport, row-vector world-to-view transforms. This
replaces camera math only, not PyTorch3D's rasterizer or its general camera API.
"""

import torch
import torch.nn.functional as F


def look_at_view_transform(dist, elev, azim):
    tensors = [item for item in (dist, elev, azim) if isinstance(item, torch.Tensor)]
    device = tensors[0].device if tensors else torch.device("cpu")
    distance, elevation, azimuth = torch.broadcast_tensors(*[
        torch.as_tensor(item, dtype=torch.float32, device=device).reshape(-1)
        for item in (dist, elev, azim)])
    elevation, azimuth = torch.deg2rad(elevation), torch.deg2rad(azimuth)
    center = torch.stack([distance*elevation.cos()*azimuth.sin(), distance*elevation.sin(),
                          distance*elevation.cos()*azimuth.cos()], -1)
    z = F.normalize(-center, dim=-1)
    up = center.new_tensor([0., 1., 0.]).expand_as(center)
    x = F.normalize(torch.cross(up, z, dim=-1), dim=-1)
    y = F.normalize(torch.cross(z, x, dim=-1), dim=-1)
    rotation = torch.stack([x, y, z], -1)
    translation = -(center[:, None] @ rotation).squeeze(1)
    return rotation, translation


class FoVPerspectiveCameras:
    def __init__(self, *, znear, zfar, device, R, T, fov):
        if R.shape != (1, 3, 3) or T.shape != (1, 3):
            raise ValueError("portable repaint camera supports exactly one camera")
        self.rotation, self.translation = R.to(device), T.to(device)
        self.near, self.far = znear, zfar
        self.focal = 1 / torch.tan(torch.as_tensor(fov, dtype=R.dtype, device=device)*torch.pi/360)

    def get_world_to_view_transform(self):
        return self

    def transform_points(self, points):
        return points @ self.rotation[0] + self.translation[0]

    def transform_points_ndc(self, points):
        view = self.transform_points(points)
        z = view[..., 2:3]
        # Visible points are in front of this camera; retain negative signs for
        # offscreen/behind-camera points rather than reflecting the projection.
        divisor = torch.where(z.abs() > 1e-8, z, torch.full_like(z, 1e-8))
        xy = view[..., :2] * self.focal / divisor
        depth = self.far/(self.far-self.near) - self.far*self.near/(self.far-self.near)/divisor
        return torch.cat([xy, depth], -1)
