"""Exercise the real GaussianModel on MPS/CPU without checkpoints or downloads.

This synthetic colour-fitting test is NOT the Repaint123 image-to-3D pipeline.
"""

import argparse
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
import torch

from gs_renderer import MiniCam, Renderer
from runtime import get_device
from sh_utils import RGB2SH


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def write_ppm(path, image):
    pixels = image.detach().clamp(0, 1).mul(255).byte().permute(1, 2, 0).cpu().numpy()
    height, width = pixels.shape[:2]
    path.write_bytes(f"P6\n{width} {height}\n255\n".encode() + pixels.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--points", type=int, default=32)
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--output", type=Path, default=Path("logs/macos-smoke"))
    args = parser.parse_args()
    if args.steps < 2 or args.points < 4 or args.size < 8:
        parser.error("steps >= 2, points >= 4 and size >= 8 are required")
    device = get_device(args.device)
    if device.type == "cuda":
        parser.error("this portable smoke test requires --device mps or --device cpu")
    np.random.seed(123)
    torch.manual_seed(123)
    renderer = Renderer(sh_degree=0, device=device)
    renderer.initialize(num_pts=args.points)
    pose = np.eye(4, dtype=np.float32)
    pose[2, 3] = 2
    camera = MiniCam(pose, args.size, args.size, math.pi/2, math.pi/2, 0.01, 100, device=device)
    features = renderer.gaussians._features_dc
    with torch.no_grad():
        before = renderer.render(camera)["image"].clone()
        original = features.clone()
        features.copy_(RGB2SH(features.new_tensor([0.15, 0.8, 0.2])).reshape(1, 1, 3))
        target = renderer.render(camera)["image"].clone()
        features.copy_(original)
    optimizer = torch.optim.Adam([features], lr=0.15)
    losses = []
    synchronize(device)
    started = time.perf_counter()
    for _ in range(args.steps):
        optimizer.zero_grad()
        # Only colours are being fitted; clear non-optimised geometry gradients.
        for name in ("_xyz", "_opacity", "_scaling", "_rotation"):
            getattr(renderer.gaussians, name).grad = None
        image = renderer.render(camera)["image"]
        loss = (image - target).square().mean()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    synchronize(device)
    elapsed = time.perf_counter() - started
    with torch.no_grad():
        after = renderer.render(camera)["image"]
        final_loss = (after - target).square().mean().item()
    if not all(math.isfinite(x) for x in losses + [final_loss]) or final_loss >= losses[0]:
        raise RuntimeError("Gaussian colour fitting failed to reduce a finite loss")
    args.output.mkdir(parents=True, exist_ok=True)
    for name, image in [("before", before), ("target", target), ("after", after)]:
        write_ppm(args.output / f"{name}.ppm", image)
    summary = dict(
        test="synthetic Gaussian colour fitting (not image-to-3D)",
        device=str(device), python=platform.python_version(), torch=torch.__version__,
        platform=platform.platform(), points=args.points, size=args.size, steps=args.steps,
        initial_loss=losses[0], final_loss=final_loss,
        reduction_percent=100 * (1-final_loss/losses[0]), elapsed_seconds=elapsed,
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
