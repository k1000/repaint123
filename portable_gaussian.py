"""Differentiable reference Gaussian rasterizer for PyTorch CPU and Apple MPS.

This is not a Metal kernel or a speed-equivalent replacement for the CUDA code.
Visibility and depth ordering are discrete; gradients flow within that ordering,
including screen-space means used by GaussianModel's densification statistics.
"""

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from sh_utils import eval_sh


@dataclass
class GaussianRasterizationSettings:
    image_height: int
    image_width: int
    tanfovx: float
    tanfovy: float
    bg: torch.Tensor
    scale_modifier: float
    viewmatrix: torch.Tensor
    projmatrix: torch.Tensor
    sh_degree: int
    campos: torch.Tensor
    prefiltered: bool
    debug: bool


def nearest_neighbor_distance_squared(points):
    """Mean squared distance to the nearest three *other* points, as in simple-knn.

    Initialization is non-differentiable. A CPU KD-tree avoids an N-by-N device
    allocation and CUDA's simple-knn extension; results return to the input device.
    """
    from scipy.spatial import cKDTree

    if len(points) < 2:
        return points.new_full((len(points),), 1e-7)
    array = points.detach().cpu().numpy()
    distances, _ = cKDTree(array).query(array, k=min(4, len(points)))
    result = (distances[:, 1:] ** 2).mean(axis=1)
    return torch.as_tensor(result, dtype=points.dtype, device=points.device)


def covariance_from_scale_rotation(scales, rotations, modifier):
    q = F.normalize(rotations, dim=-1)
    w, x, y, z = q.unbind(-1)
    rotation = torch.stack([
        1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y),
        2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x),
        2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y),
    ], dim=-1).reshape(-1, 3, 3)
    transform = rotation * (scales * modifier).unsqueeze(-2)
    return transform @ transform.transpose(-1, -2)


class GaussianRasterizer:
    def __init__(self, raster_settings, tile_size=16):
        self.settings = raster_settings
        if tile_size < 1:
            raise ValueError("tile_size must be positive")
        self.tile_size = tile_size

    def __call__(self, means3D, means2D, opacities, shs=None,
                 colors_precomp=None, scales=None, rotations=None,
                 cov3D_precomp=None):
        s = self.settings
        h, w = s.image_height, s.image_width
        points_h = F.pad(means3D, (0, 1), value=1)
        camera = points_h @ s.viewmatrix
        clip = points_h @ s.projmatrix
        z = camera[:, 2]
        safe_z = z.clamp_min(1e-6)
        safe_w = clip[:, 3:4].clamp_min(1e-6)
        ndc = clip[:, :3] / safe_w
        xy = ((ndc[:, :2] + 1) * means3D.new_tensor([w, h]) - 1) / 2
        xy = xy + means2D[:, :2]

        if cov3D_precomp is not None:
            a, b, c, d, e, f = cov3D_precomp.unbind(-1)
            covariance = torch.stack([a, b, c, b, d, e, c, e, f], -1).reshape(-1, 3, 3)
        else:
            covariance = covariance_from_scale_rotation(scales, rotations, s.scale_modifier)
        rotation = s.viewmatrix[:3, :3]
        camera_cov = rotation.T @ covariance @ rotation
        # Clamp the covariance Jacobian outside the central field of view, as
        # Gaussian splatting does, without clamping the projected centre itself.
        tx = (camera[:, 0] / safe_z).clamp(-1.3*s.tanfovx, 1.3*s.tanfovx)
        ty = (camera[:, 1] / safe_z).clamp(-1.3*s.tanfovy, 1.3*s.tanfovy)
        fx, fy = w / (2*s.tanfovx), h / (2*s.tanfovy)
        zero = torch.zeros_like(z)
        jacobian = torch.stack([
            fx/safe_z, zero, -fx*tx/safe_z,
            zero, fy/safe_z, -fy*ty/safe_z,
        ], dim=-1).reshape(-1, 2, 3)
        cov2 = jacobian @ camera_cov @ jacobian.transpose(-1, -2)
        cov2 = cov2 + torch.eye(2, dtype=means3D.dtype, device=means3D.device) * 0.3
        a, b, c = cov2[:, 0, 0], cov2[:, 0, 1], cov2[:, 1, 1]
        determinant = (a*c - b*b).clamp_min(1e-12)
        conic = torch.stack([c, -b, a], -1) / determinant[:, None]
        largest = (a+c) / 2 + torch.sqrt(((a-c)/2)**2 + b*b + 1e-12)
        # Cover every pixel above the 1/255 alpha cutoff. Three sigma alone
        # clips high-opacity tails differently depending on tile boundaries.
        support_sigma = math.sqrt(2 * math.log(255))
        radii = torch.ceil(support_sigma * torch.sqrt(largest)).detach()
        visible = ((z > 0) & (clip[:, 3] > 0) & (ndc[:, 2] >= 0) & (ndc[:, 2] <= 1)
                   & (xy[:, 0] + radii >= 0) & (xy[:, 0] - radii < w)
                   & (xy[:, 1] + radii >= 0) & (xy[:, 1] - radii < h))
        radii = torch.where(visible, radii, torch.zeros_like(radii))

        if colors_precomp is None:
            directions = F.normalize(means3D - s.campos, dim=-1)
            colors = (eval_sh(s.sh_degree, shs.transpose(1, 2), directions) + 0.5).clamp_min(0)
        else:
            colors = colors_precomp
        order = torch.argsort(z.detach())
        rows = []
        for top in range(0, h, self.tile_size):
            tiles = []
            bottom = min(top + self.tile_size, h)
            for left in range(0, w, self.tile_size):
                right = min(left + self.tile_size, w)
                hits = (visible & (xy[:, 0] + radii >= left) & (xy[:, 0] - radii < right)
                        & (xy[:, 1] + radii >= top) & (xy[:, 1] - radii < bottom))
                indices = order[hits[order]]
                yy, xx = torch.meshgrid(
                    torch.arange(top, bottom, device=means3D.device, dtype=means3D.dtype),
                    torch.arange(left, right, device=means3D.device, dtype=means3D.dtype), indexing="ij")
                pixels = torch.stack([xx, yy], -1).reshape(-1, 2)
                rgb = means3D.new_zeros((len(pixels), 3))
                depth = means3D.new_zeros((len(pixels), 1))
                transmission = means3D.new_ones((len(pixels), 1))
                # Chunking bounds per-operation workspace, not total autograd
                # memory. Use small scenes/resolutions for this reference path.
                for start in range(0, len(indices), 64):
                    idx = indices[start:start+64]
                    delta = pixels[None] - xy[idx, None]
                    dx, dy = delta.unbind(-1)
                    q = conic[idx]
                    power = -0.5 * (q[:, 0, None]*dx*dx + 2*q[:, 1, None]*dx*dy + q[:, 2, None]*dy*dy)
                    alpha = (opacities[idx] * torch.exp(power)).clamp(0, 0.99)
                    alpha = torch.where(alpha >= 1/255, alpha, torch.zeros_like(alpha))
                    prefix = torch.cumprod(torch.cat([torch.ones_like(alpha[:1]), 1-alpha], 0), 0)
                    weights = prefix[:-1] * alpha
                    rgb = rgb + transmission * (weights.T @ colors[idx])
                    depth = depth + transmission * (weights.T @ z[idx, None])
                    transmission = transmission * prefix[-1, :, None]
                rgb = rgb + transmission * s.bg
                tiles.append(torch.cat([rgb, depth, 1-transmission], -1).reshape(bottom-top, right-left, 5))
            rows.append(torch.cat(tiles, dim=1))
        image = torch.cat(rows, dim=0).permute(2, 0, 1)
        # A fully culled view still needs zero gradients for training and
        # screen-space densification, rather than a detached constant image.
        for value in (means3D, means2D, opacities, colors_precomp, shs,
                      scales, rotations, cov3D_precomp):
            if value is not None:
                image = image + value.sum() * 0
        return image[:3], radii, image[3:4], image[4:5]
