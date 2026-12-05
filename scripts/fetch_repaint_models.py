"""Fetch pinned SD1.5, depth ControlNet and IP-Adapter safetensors to data storage."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storage import prepare_storage
from scripts.fetch_zero123 import fetch_snapshot

SNAPSHOTS = [
    ("stable-diffusion-v1-5/stable-diffusion-v1-5", "451f4fe16113bff5a5d2269ed5ad43b0592e9a14", "sd15",
     ["model_index.json", "README.md", "feature_extractor/*.json", "scheduler/*.json",
      "tokenizer/*.json", "tokenizer/*.txt", "safety_checker/config.json", "safety_checker/model.fp16.safetensors",
      "text_encoder/config.json", "text_encoder/model.fp16.safetensors", "unet/config.json",
      "unet/diffusion_pytorch_model.fp16.safetensors", "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors"]),
    ("lllyasviel/control_v11f1p_sd15_depth", "539f99181d33db39cf1af2e517cd8056785f0a87", "controlnet-depth",
     ["config.json", "README.md", "diffusion_pytorch_model.fp16.safetensors"]),
    ("h94/IP-Adapter", "018e402774aeeddd60609b4ecdb7e298259dc729", "ip-adapter",
     ["README.md", "models/image_encoder/*.json", "models/image_encoder/model.safetensors",
      "models/ip-adapter-plus_sd15.safetensors"]),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", type=Path, required=True)
    args = parser.parse_args()
    root = prepare_storage(args.storage)
    for repo, revision, directory, patterns in SNAPSHOTS:
        fetch_snapshot(root, repo, revision, directory, patterns)


if __name__ == "__main__":
    main()
