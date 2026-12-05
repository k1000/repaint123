"""Project-scoped data/cache paths; never relocate credentials or a virtualenv."""

import os
from pathlib import Path


def prepare_storage(path):
    root = Path(path).expanduser().absolute()
    if len(root.parts) >= 3 and root.parts[1] == "Volumes":
        volume = Path(*root.parts[:3])
        if not os.path.ismount(volume):
            raise RuntimeError(f"external storage is not mounted: {volume}")
    root.mkdir(parents=True, exist_ok=True)
    return root


def configure_caches(root):
    paths = {"HF_HUB_CACHE": root/"cache/huggingface", "HF_XET_CACHE": root/"cache/xet",
             "TORCH_HOME": root/"cache/torch"}
    for key, path in paths.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    # Deliberately do not set HF_HOME/HF_TOKEN_PATH/XDG_CACHE_HOME: credentials
    # must stay on the internal SSD, not an unencrypted exFAT data volume.
