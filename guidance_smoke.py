"""Run real local Zero123 novel-view inference and an SDS backward pass on Mac.

This validates guidance only, not the complete Repaint123 reconstruction/refinement.
No model code or weights are fetched: --model must point to a local snapshot.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from guidance.zero123_utils import Zero123
from runtime import get_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--device", default="mps", choices=["mps", "cpu"])
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--fp32", action="store_true")
    args = parser.parse_args()
    if not args.model.is_dir() or args.steps < 1:
        parser.error("--model must be an existing local directory and --steps must be positive")
    device = get_device(args.device)
    torch.manual_seed(123)
    np.random.seed(123)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.input:
        image = Image.open(args.input).convert("RGBA")
        background = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(background, image).convert("RGB").resize((256, 256))
    else:
        image = Image.new("RGB", (256, 256), "white")
        draw = ImageDraw.Draw(image)
        draw.polygon([(128, 40), (210, 85), (128, 130), (46, 85)], fill="#f2bd46")
        draw.polygon([(46, 85), (128, 130), (128, 220), (46, 175)], fill="#3fa68c")
        draw.polygon([(128, 130), (210, 85), (210, 175), (128, 220)], fill="#24766b")
    image.save(args.output / "input.png")
    tensor = torch.from_numpy(np.array(image).astype(np.float32)/255).permute(2, 0, 1)[None].to(device)
    started = time.perf_counter()
    guidance = Zero123(device, fp16=not args.fp32, model_path=str(args.model), local_files_only=True)
    guidance.pipe.set_progress_bar_config(disable=True)
    guidance.get_img_embeds(tensor)
    novel = guidance.refine(tensor, [0], [90], [0], steps=args.steps, strength=0)
    if not torch.isfinite(novel).all().item():
        raise RuntimeError("novel view contains non-finite pixels")
    pixels = novel[0].detach().float().clamp(0, 1).mul(255).byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(pixels).save(args.output / "novel-view.png")
    variable = tensor.detach().clone().requires_grad_()
    loss = guidance.train_step(variable, [0], [90], [0], step_ratio=0.5)
    loss.backward()
    gradient = variable.grad
    if gradient is None or not torch.isfinite(gradient).all().item() or gradient.abs().sum().item() == 0:
        raise RuntimeError("SDS backward did not produce finite nonzero input gradients")
    summary = dict(test="real Zero123 inference + SDS backward (not full image-to-3D)",
                   device=str(device), dtype=str(guidance.dtype), torch=torch.__version__,
                   model=str(args.model), steps=args.steps, shape=list(novel.shape),
                   sds_loss=loss.item(), gradient_abs_mean=gradient.abs().mean().item(),
                   elapsed_seconds=time.perf_counter()-started)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
