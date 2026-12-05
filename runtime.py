"""Device selection shared by the CUDA and portable Gaussian renderers."""

import os
import time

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


class DeviceTimer:
    def __init__(self, device):
        self.device = device
        self.synchronize()
        self.started = time.perf_counter()

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def elapsed_ms(self):
        self.synchronize()
        return (time.perf_counter() - self.started) * 1000


def load_options(path, overrides):
    if str(path).lower().endswith(".json"):
        import json
        from pathlib import Path
        from types import SimpleNamespace

        values = json.loads(Path(path).read_text())
        for item in overrides:
            key, separator, value = item.partition("=")
            if not separator or key not in values:
                raise ValueError(f"unknown or malformed config override: {item}")
            try:
                values[key] = json.loads(value)
            except json.JSONDecodeError:
                values[key] = value
        return SimpleNamespace(**values)
    from omegaconf import OmegaConf
    return OmegaConf.merge(OmegaConf.load(path), OmegaConf.from_cli(overrides))


def empty_cache(device):
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()
