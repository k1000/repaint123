"""Vendor pinned CPython 3.11 arm64 native wheels without exFAT hardlinks/chmod.

Does not create a virtualenv, run wheel scripts, install dependencies, or change
an existing Python environment. Add the printed target to this app's PYTHONPATH.
"""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import platform
import shutil
import sys
import urllib.request
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storage import prepare_storage

WHEELS = [
    ("PyMCubes", "0.1.6", "PyMCubes-0.1.6-cp311-cp311-macosx_11_0_arm64.whl", "8f1246d4ef9dee648a111060aac95f0b99f9b36c937436e75af4cae57b5f50f7"),
    ("xatlas", "0.0.11", "xatlas-0.0.11-cp311-cp311-macosx_11_0_arm64.whl", "68c2e52266a0126d48ae79634f3a9d476aaebc83eda7a15b767e122241c2adbe"),
    ("pymeshlab", "2025.7.post1", "pymeshlab-2025.7.post1-cp311-cp311-macosx_11_0_arm64.whl", "d4d2e9b9ef05b4205bb61b83326287a140ef87220bb0485c1caf42c446f41d37"),
    ("plyfile", "1.1.3", "plyfile-1.1.3-py3-none-any.whl", "581302f07b1c298431dcaa9038bba2ae80f3f7868b29ccb826a07bc4488ff38a"),
    ("opencv-python-headless", "4.12.0.88", "opencv_python_headless-4.12.0.88-cp37-abi3-macosx_13_0_arm64.whl", "1e58d664809b3350c1123484dd441e1667cd7bed3086db1b9ea1b6f6cb20b50e"),
    ("trimesh", "5.2.2", "trimesh-5.2.2-py3-none-any.whl", "579ab2cf8e4eef32d15b2915843f16dac87c8142530c833309c28c3e54dee7c9"),
]


def unpack_wheel(path, target):
    with zipfile.ZipFile(path) as archive:
        mapped = []
        for item in archive.infolist():
            name = PurePosixPath(item.filename)
            if name.is_absolute() or ".." in name.parts:
                raise ValueError(f"unsafe wheel path: {item.filename}")
            parts = name.parts
            if parts[0].endswith(".data"):
                if len(parts) < 3 or parts[1] not in {"purelib", "platlib"}:
                    raise ValueError(f"unsupported wheel install scheme: {item.filename}")
                parts = parts[2:]
            destination = target.joinpath(*parts)
            if not destination.resolve().is_relative_to(target.resolve()):
                raise ValueError(f"wheel escapes target: {item.filename}")
            mapped.append((item, destination))
        for item, destination in mapped:
            if item.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(item) as source, destination.open("wb") as output:
                    shutil.copyfileobj(source, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", required=True, type=Path)
    args = parser.parse_args()
    if (platform.system() != "Darwin" or platform.machine() != "arm64"
            or sys.version_info[:2] != (3, 11) or int(platform.mac_ver()[0].split(".")[0]) < 13):
        parser.error("these pinned wheels require macOS 13+ arm64 and Python 3.11")
    root = prepare_storage(args.storage)
    target, cache = root/"vendor/cp311", root/"vendor/wheels"
    target.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    for name, version, filename, digest in WHEELS:
        path = cache/filename
        if not path.exists():
            with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{version}/json", timeout=30) as response:
                metadata = json.load(response)
            entry = next(item for item in metadata["urls"] if item["filename"] == filename)
            if entry["digests"]["sha256"] != digest:
                raise RuntimeError(f"PyPI checksum does not match pinned {name}")
            partial = path.with_suffix(".partial")
            with urllib.request.urlopen(entry["url"], timeout=120) as source, partial.open("wb") as output:
                shutil.copyfileobj(source, output)
            if hashlib.sha256(partial.read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"download checksum mismatch: {filename}")
            partial.replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"cached checksum mismatch: {filename}")
        unpack_wheel(path, target)
        print(f"Verified and unpacked {name} {version}")
    print(f"PYTHONPATH={target}")


if __name__ == "__main__":
    main()
