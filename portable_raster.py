"""Small-scene CPU/MPS triangle rasterizer using differentiable PyTorch ops.

Implements the subset of nvdiffrast used by mesh_renderer. Single view, hard
visibility, perspective-correct attributes and bilinear textures. No analytic
silhouette gradients or mipmapping; use Renderer.render(ssaa=2) for supersampling.
Triangles crossing the eye plane must be clipped before calling this backend.
"""

import torch


def rasterize(context, positions, triangles, resolution, tile_size=16):
    if positions.ndim != 3 or positions.shape[0] != 1 or positions.shape[-1] != 4:
        raise ValueError("portable rasterization supports one [1,N,4] clip-space view")
    height, width = resolution
    if height < 1 or width < 1 or tile_size < 1:
        raise ValueError("resolution and tile_size must be positive")
    faces = triangles.long()
    clip = positions[0][faces]
    w = clip[..., 3]
    if ((w > 0).any(-1) & (w <= 0).any(-1)).any().item():
        raise ValueError("triangles crossing the eye plane require explicit clipping")
    safe_w = w.clamp_min(1e-8)
    ndc = clip[..., :3] / safe_w[..., None]
    xy = ((ndc[..., :2] + 1) * positions.new_tensor([width, height]) - 1) / 2
    a, b, c = xy.unbind(1)
    denominator = (b[:, 1]-c[:, 1])*(a[:, 0]-c[:, 0]) + (c[:, 0]-b[:, 0])*(a[:, 1]-c[:, 1])
    nondegenerate = denominator.abs() > 1e-10
    denominator = torch.where(nondegenerate, denominator, torch.ones_like(denominator))
    valid = nondegenerate & (w > 0).all(-1)
    lower, upper = xy.amin(1), xy.amax(1)
    rows = []
    for top in range(0, height, tile_size):
        bottom = min(top+tile_size, height)
        tiles = []
        for left in range(0, width, tile_size):
            right = min(left+tile_size, width)
            hit = valid & (upper[:, 0] >= left) & (lower[:, 0] < right) & (upper[:, 1] >= top) & (lower[:, 1] < bottom)
            indices = torch.nonzero(hit).flatten()
            yy, xx = torch.meshgrid(
                torch.arange(top, bottom, dtype=positions.dtype, device=positions.device),
                torch.arange(left, right, dtype=positions.dtype, device=positions.device), indexing="ij")
            x, y = xx.flatten()[None], yy.flatten()[None]
            # Visible NDC depth is [-1,1]. A finite sentinel avoids leaving Inf
            # in recycled MPS buffers consumed by beta=0 matrix accumulators.
            best_z = positions.new_full((xx.numel(),), 2.0)
            best_bary = positions.new_zeros((xx.numel(), 2))
            best_face = positions.new_zeros((xx.numel(),))
            for start in range(0, len(indices), 32):
                idx = indices[start:start+32]
                aa, bb, cc = a[idx], b[idx], c[idx]
                px, py = x - cc[:, 0, None], y - cc[:, 1, None]
                u = ((bb[:, 1]-cc[:, 1])[:, None]*px + (cc[:, 0]-bb[:, 0])[:, None]*py) / denominator[idx, None]
                v = ((cc[:, 1]-aa[:, 1])[:, None]*px + (aa[:, 0]-cc[:, 0])[:, None]*py) / denominator[idx, None]
                affine = torch.stack([u, v, 1-u-v], -1)
                z = (affine * ndc[idx, None, :, 2]).sum(-1)
                inside = (affine >= -1e-7).all(-1) & (z >= -1) & (z <= 1)
                z = torch.where(inside, z, torch.full_like(z, 2.0))
                nearest, which = z.min(0)
                perspective = affine / safe_w[idx, None]
                perspective = perspective / perspective.sum(-1, keepdim=True).clamp_min(1e-8)
                pixels = torch.arange(xx.numel(), device=positions.device)
                chosen_bary = perspective[which, pixels, :2]
                replace = nearest < best_z
                best_z = torch.where(replace, nearest, best_z)
                best_bary = torch.where(replace[:, None], chosen_bary, best_bary)
                best_face = torch.where(replace, (idx[which] + 1).to(positions.dtype), best_face)
            best_z = torch.where(best_face > 0, best_z, torch.zeros_like(best_z))
            tile = torch.cat([best_bary, best_z[:, None], best_face[:, None]], -1)
            tiles.append(tile.reshape(bottom-top, right-left, 4))
        rows.append(torch.cat(tiles, 1))
    result = torch.cat(rows, 0)[None] + positions.sum()*0
    return result, None


def interpolate(attributes, raster, triangles, rast_db=None, diff_attrs=None):
    if attributes.ndim != 3 or attributes.shape[0] != 1:
        raise ValueError("portable interpolation supports attributes [1,N,C]")
    if len(triangles) == 0:
        return raster[..., :1] * attributes.new_zeros((attributes.shape[-1],)) + attributes.sum()*0, None
    face_id = raster[..., 3].long() - 1
    corners = triangles.long()[face_id.clamp_min(0)]
    values = attributes[0][corners]
    uv = raster[..., :2]
    weights = torch.cat([uv, 1-uv.sum(-1, keepdim=True)], -1)
    interpolated = (values * weights[..., None]).sum(-2)
    return torch.where(face_id[..., None] >= 0, interpolated, torch.zeros_like(interpolated)), None


def texture(tex, uv, uv_da=None, filter_mode="linear", boundary_mode="wrap"):
    if filter_mode not in {"linear", "linear-mipmap-linear", "nearest"}:
        raise ValueError(f"unsupported texture filter: {filter_mode}")
    if boundary_mode not in {"wrap", "clamp", "zero"}:
        raise ValueError(f"unsupported texture boundary: {boundary_mode}")
    height, width = tex.shape[1:3]
    coords = uv * uv.new_tensor([width, height]) - 0.5
    batch = torch.arange(len(tex), device=tex.device)[:, None, None]

    def fetch(x, y):
        if boundary_mode == "wrap":
            x, y = x.remainder(width), y.remainder(height)
        else:
            valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
            x, y = x.clamp(0, width-1), y.clamp(0, height-1)
        value = tex[batch, y, x]
        if boundary_mode == "zero":
            value = value * valid[..., None]
        return value

    if filter_mode == "nearest":
        index = torch.round(coords).long()
        return fetch(index[..., 0], index[..., 1])
    # Explicit gathers avoid grid_sample backward, absent on PyTorch 2.7 MPS.
    # Modulo on integer neighbours provides true periodic bilinear filtering.
    lower = torch.floor(coords)
    index = lower.long()
    x, y = index.unbind(-1)
    frac = coords - lower
    fx, fy = frac[..., 0:1], frac[..., 1:2]
    return ((1-fy)*((1-fx)*fetch(x, y) + fx*fetch(x+1, y))
            + fy*((1-fx)*fetch(x, y+1) + fx*fetch(x+1, y+1)))


def sample_grid_zero(image, grid, mode="bilinear"):
    """align_corners=False zero-padded reprojection without MPS grid_sampler."""
    if mode not in {"bilinear", "nearest"}:
        raise ValueError(f"unsupported reprojection mode: {mode}")
    value = texture(image.permute(0, 2, 3, 1), (grid+1)/2,
                    filter_mode="linear" if mode == "bilinear" else "nearest",
                    boundary_mode="zero")
    return value.permute(0, 3, 1, 2)


def antialias(colour, raster, positions, triangles):
    """No analytic edge AA in this reference backend; Renderer provides SSAA."""
    return colour
