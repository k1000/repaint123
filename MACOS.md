# Experimental native Apple Silicon port

Both **headless stages** have run on a real Mac: RGBA image → Gaussian/SDS
reconstruction → textured coarse GLB → progressive front/bidirectional repainting
→ refined GLB. This is a working research port, **not** a paper-quality, speed,
CUDA-equivalence or commercial-clearance claim.

The preview used a deliberately small synthetic cube fixture. Its front is
recognisable, but side/back geometry is rough and contains holes. Do not treat
this preset as production-ready asset generation.

## What runs

- Gaussian and triangle rendering on PyTorch MPS or CPU without CUDA extensions.
- Gaussian optimisation, nearest-neighbour initialization, densification/pruning.
- Real Zero123-XL novel-view inference and SDS input gradients on MPS.
- Coarse `main.py` training, marching cubes, mesh cleanup, UV unwrapping, texture
  baking and self-contained GLB export.
- `main2.py` progressive repainting: DDIM inversion, depth ControlNet, IP-Adapter,
  reference KV cache, facade/side painting, bidirectional back painting and texture
  fitting. A descriptive prompt replaces the unavailable private caption model.
- Pinned, safetensors-only public checkpoints; no remote model Python execution.

Gaussian/triangle tensor operations and neural inference run on MPS. KD-tree
initialization, mesh extraction/cleanup, UV generation and a small DDNM SVD use
CPU tools. This is **not** an all-GPU Metal kernel implementation.

## Storage and environment

On the development machine, project data is isolated at:

```text
/Volumes/T5 EVO/offloaded-from-macbook/Users/kamil/Development/_MY/byit/repaint123/
  models/        # about 8.6 GB of selected checkpoint/config files
  vendor/cp311/  # app-scoped native wheels, not a virtualenv
  vendor/wheels/ # original SHA-256-verified wheel archives
  cache/         # project HF/Torch caches
  outputs/       # inputs, generated views, GLBs, logs and receipts
```

Code and Python environments remain on the internal APFS SSD. Existing global
caches/credentials were not moved. `HF_HOME` and token paths are deliberately not
redirected to unencrypted exFAT. Never put a virtualenv on the EVO drive.

Tested: arm64 macOS 27.2.1, 48 GiB RAM. Core tests pass with Python 3.10/PyTorch
2.7.1 and Python 3.11/PyTorch 2.10.0. Real guidance/repainting was verified with the
Python 3.11 environment pinned in `requirements-macos-guidance.txt`.

### New environment (only when internal disk space is sufficient)

Keep at least 15 GiB free internally **plus** space for the new environment.
An existing compatible environment can instead be used read-only. Development
verification reused existing environments; it did not install into them.

```sh
uv venv --python 3.11 "$HOME/.venvs/repaint123"
PY="$HOME/.venvs/repaint123/bin/python"
UV_LINK_MODE=copy uv pip install --python "$PY" -r requirements-macos-guidance.txt
```

The native extraction/mesh/OpenCV wheels can be stored separately on exFAT:

```sh
DATA="/Volumes/T5 EVO/offloaded-from-macbook/Users/kamil/Development/_MY/byit/repaint123"
"$PY" scripts/fetch_macos_dependencies.py --storage "$DATA"
"$PY" scripts/fetch_zero123.py --storage "$DATA"
"$PY" scripts/fetch_repaint_models.py --storage "$DATA"
```

The native-wheel helper requires macOS 13+ arm64 and CPython 3.11. It verifies
pinned SHA-256 checksums and copies wheel contents without hardlinks, chmod or
install scripts. It handles wheel `purelib`/`platlib` mappings. `uv pip --target`
on this exFAT drive failed with error 45 even with copy mode; do not use that as
the external dependency setup path.

Model downloads are pinned to explicit Hub revisions. Only selected configs,
tokenizer data, model cards and safetensors are fetched; weights are verified
against Hub LFS SHA-256 values. Allow roughly 10 GiB externally for weights,
native libraries and test outputs, plus future output space. The helper refuses
a missing `/Volumes/...` mount before creating data paths.

### Configure one shell/process, not global caches

```sh
export PYTHONPATH="$DATA/vendor/cp311${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_CACHE="$DATA/cache/huggingface"
export TORCH_HOME="$DATA/cache/torch"
export REPAINT_ZERO123_MODEL="$DATA/models/zero123-xl"
export REPAINT_MODEL_ROOT="$DATA/models"
export HF_HUB_OFFLINE=1
```

Use the same CPython 3.11 interpreter for the vendored binary wheels. The original
README's CUDA rasterizer installation commands do not apply on macOS.

## Run

### Tests and small renderer smoke

```sh
"$PY" -m unittest discover -s tests -v
"$PY" macos_smoke.py --device mps --output "$DATA/outputs/gaussian-smoke"
```

Core-only tests need `requirements-macos-core.txt`, not model weights. Optional
refinement tests skip if their dependencies are absent; MPS-specific tests skip
on Linux. The full environment exercises those optional tests too. CI checks both
CPU dependency profiles without downloading checkpoints; it is not MPS evidence.

### Real Zero123 guidance smoke

```sh
"$PY" guidance_smoke.py --device mps \
  --model "$DATA/models/zero123-xl" \
  --output "$DATA/outputs/guidance-smoke" --steps 50
```

This generates its own procedural cube input, synthesises a novel view and checks
finite, nonzero SDS input gradients. It does **not** itself reconstruct a mesh.
It is local-files-only and does not download weights implicitly.

### Coarse image-to-GLB

Supply a rights-cleared **RGBA** image with an alpha mask. RGB background removal
requires optional `rembg` and is not included in the verified setup.

```sh
"$PY" main.py --config configs/image-macos.json \
  "input=/absolute/path/object_rgba.png" \
  "outdir=$DATA/outputs/object" save_path=object \
  iters=200 position_lr_max_steps=200 density_start_iter=1000 density_thresh=0.3
```

The default JSON preset is a cheap 30-step plumbing smoke; the command above uses
200 steps. Outputs include `object_model.ply` and `object_mesh.glb`. The preset
uses 256 initial splats, 64px reference images, 32/64px novel views and a 128px
texture. `density_start_iter=1000` disables densification for this bounded run;
densification itself is covered by separate CPU/MPS regression tests.

### Progressive repainting and refinement

```sh
PYTHONWARNINGS=error::RuntimeWarning \
"$PY" main2.py --config configs/refine-macos.json \
  "input=/absolute/path/object_rgba.png" \
  "mesh=$DATA/outputs/object/object_mesh.glb" \
  "outdir=$DATA/outputs/object-refined" \
  "prompt=a concise description of the object"
```

The native verification preset uses 256px references, 20 diffusion steps, four
views (0°, 90°, 270°, 180°) and eight texture-training steps. It exercises both
facade and bidirectional repainting and writes `refined-macos.glb` plus debug
views. These are bounded verification settings, not recommended final quality.

Progressive repainting intentionally computes in **FP32** on MPS. Checkpoints use
the fp16 on-disk variant to reduce downloads, then load into FP32. Zero123's
separate FP16 path was verified. Automatic InternVL captioning, GUI mode and the
other optional text/MVDream/ImageDream workflows are not verified by this port.

## Verification evidence

- 54 local tests: all passed in the full Python 3.11/PyTorch 2.10 environment;
  the core Python 3.10/PyTorch 2.7 profile skips optional guidance tests.
- Synthetic Gaussian colour fitting: 95.4% loss reduction on CPU and MPS.
- Real Zero123: 50-step 256×256 novel view, finite SDS loss and nonzero gradients.
- Real coarse run: 200 iterations on MPS completed, then marching cubes, cleanup,
  UV unwrap and texture baking exported a GLB.
- Real progressive run: facade/side and bidirectional back repainting completed;
  the eight-step refinement loop took about 77 seconds, excluding initial setup.
- Refined output independently loaded by Trimesh: 57,383 triangles, one node,
  one material, embedded 128px PNG, 1,782,156 bytes, finite geometry/normals. It
  fits xplain's current basic size/geometry/texture caps; it was **not** uploaded
  to or tested inside xplain.
- The 30-step coarse output was visibly poor; a larger 1,024-splat/128px run hit
  the 300-second execution limit before completion. Neither is a speed benchmark.

Successful-run data and contact sheet are under
`$DATA/outputs/refined-cube-step-cache/`; failed/interrupted experiment logs were
retained separately. Do not mistake a valid GLB for validated visual quality.

## Important portability fixes

- Portable differentiable Gaussian and triangle backends replace CUDA kernels.
  Triangle textures use explicit bilinear gathers: PyTorch 2.7 MPS lacks
  `grid_sample` backward. Depth reprojection also uses explicit zero-padded
  gathers on MPS: its identity-camera/strided-input regressions now match CPU.
  There is no analytic silhouette AA or mipmapping; `ssaa` provides supersampling.
  Eye-plane-crossing triangles require clipping.
- Device-aware allocation/timing, headless imports, RGBA input, JSON configs and
  the missing texture-splat module enable the original coarse trainer.
- A small pure-tensor camera subset replaces the PyTorch3D camera dependency.
- DDNM derives latent dimensions instead of assuming 512px images; its small SVD
  is explicitly performed on CPU for MPS.
- On this MPS stack, `baddbmm(input, q, k, beta=0)` propagates Inf/NaN from its
  supposedly ignored input. IP attention now uses equivalent scratch-free BMM;
  the rasterizer also uses finite NDC-depth sentinels. Regression tests cover
  poisoned accumulators and CPU/MPS numerical parity.
- KV-cache selection follows scheduler timesteps, not UNet call count, preserving
  repeated RePaint evaluations without running past the primed cache.

The tensor rasterizers are correctness-oriented reference backends, not native
Metal shaders. Large scenes and autograd can consume substantial memory. The
upstream 5,000-splat/512px settings and two-minute claim are **not** validated on
Mac. NVIDIA/CUDA execution was retained but not retested on NVIDIA hardware.

## Licensing and safe use

Upstream licences remain in place. The root MIT badge does not erase the relevant
Gaussian-Splatting non-commercial restrictions. SD/ControlNet/IP-Adapter/Zero123
weights and input/output asset rights need separate review. The inherited custom
repainting pipeline is a local research workflow, not a production safety-filter
or hosted service. No commercial clearance, deployment or publishing is implied.
