"""Download a pinned safetensors-only Zero123 snapshot to project data storage."""

import argparse
import hashlib
import fnmatch
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storage import prepare_storage, configure_caches

REPO = "ashawkey/zero123-xl-diffusers"
REVISION = "10e9e8e75adaa3bf77f5ac9c381419016fed68c7"


def fetch_snapshot(root, repo, revision, directory, patterns):
    configure_caches(root)
    # Configure caches before importing the Hub; do not move HF_HOME/tokens.
    from huggingface_hub import model_info, snapshot_download
    info = model_info(repo, revision=revision, files_metadata=True, token=False)
    files = [item for item in info.siblings if any(fnmatch.fnmatch(item.rfilename, pattern) for pattern in patterns)]
    target = root/"models"/directory
    print(f"Snapshot: {repo}@{revision}; {sum(item.size or 0 for item in files)} bytes", flush=True)
    snapshot_download(repo, revision=revision, local_dir=target,
                      allow_patterns=patterns, max_workers=2, token=False)
    receipt = []
    for item in files:
        path = target/item.rfilename
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        expected = getattr(item.lfs, "sha256", None)
        if expected is not None and digest != expected:
            raise RuntimeError(f"model checksum mismatch: {item.rfilename}")
        receipt.append(dict(path=item.rfilename, bytes=path.stat().st_size, sha256=digest))
    (target/"download-receipt.json").write_text(json.dumps(dict(repo=repo, revision=revision, files=receipt), indent=2)+"\n")
    print(f"Verified local snapshot: {target}")
    print("Remote model Python and pickle weights were not downloaded.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", type=Path, required=True)
    args = parser.parse_args()
    root = prepare_storage(args.storage)
    fetch_snapshot(root, REPO, REVISION, "zero123-xl", ["*.json", "*.safetensors", "README.md"])


if __name__ == "__main__":
    main()
