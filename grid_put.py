"""Portable bilinear texture splatting for the coarse-stage texture baker."""

import torch
import torch.nn.functional as F


def linear_grid_put_2d(height, width, coords, values):
    # Coordinates are (row, column), normalised to [-1,1], as used in main.py.
    position = (coords.clamp(-1, 1)+1) / 2 * coords.new_tensor([height-1, width-1])
    lower = torch.floor(position)
    fraction = position - lower
    lower = lower.long()
    result = values.new_zeros((height*width, values.shape[-1]))
    count = values.new_zeros((height*width, 1))
    for dy, dx in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        y = (lower[:, 0]+dy).clamp(0, height-1)
        x = (lower[:, 1]+dx).clamp(0, width-1)
        weight = (fraction[:, 0] if dy else 1-fraction[:, 0]) * (fraction[:, 1] if dx else 1-fraction[:, 1])
        index = y*width+x
        result.index_add_(0, index, values*weight[:, None])
        count.index_add_(0, index, weight[:, None])
    return result.reshape(height, width, -1), count.reshape(height, width, 1)


def mipmap_linear_grid_put_2d(height, width, coords, values, min_resolution=32, return_count=False):
    result, count = linear_grid_put_2d(height, width, coords, values)
    h, w = height//2, width//2
    while min(h, w) >= min_resolution:
        coarse, coarse_count = linear_grid_put_2d(h, w, coords, values)
        coarse = F.interpolate(coarse.permute(2, 0, 1)[None], (height, width), mode="bilinear", align_corners=True)[0].permute(1, 2, 0)
        coarse_count = F.interpolate(coarse_count.permute(2, 0, 1)[None], (height, width), mode="bilinear", align_corners=True)[0].permute(1, 2, 0)
        missing = count < 1e-8
        result = torch.where(missing, coarse, result)
        count = torch.where(missing, coarse_count, count)
        h, w = h//2, w//2
    if return_count:
        return result, count
    return result / count.clamp_min(1e-8)
