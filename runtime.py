"""Device selection shared by the CUDA and portable Gaussian renderers."""

import os

import torch


def get_device(requested=None):
    requested = str(requested or os.environ.get("REPAINT_DEVICE", "auto"))
    try:
        device = torch.device(requested) if requested != "auto" else None
    except RuntimeError as error:
        raise ValueError(f"Unsupported device: {requested}") from error
    if device is None:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; use REPAINT_DEVICE=mps or cpu")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable; use REPAINT_DEVICE=cpu")
    if device.type not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"Unsupported device: {requested}")
    return device


def empty_cache(device):
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()
