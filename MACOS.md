# Native macOS port — experimental Gaussian core

**Status: first milestone only. The full Repaint123 image-to-3D application is
NOT ported yet.** The original `main.py`, `main2.py` and Gradio commands are not
supported on macOS by this branch. No checkpoint-driven generation or GLB export
has been validated on Mac.

## What runs now

- `GaussianModel`, `MiniCam` and `Renderer` from `gs_renderer.py` on Apple MPS or
  CPU, with device selection via `device=` or `REPAINT_DEVICE=mps|cpu|cuda|auto`.
- Differentiable, anisotropic Gaussian projection and front-to-back compositing,
  precomputed covariances, spherical harmonics and screen-space gradients.
- Gaussian training setup, Adam, opacity reset, densification and pruning.
- Non-CUDA nearest-three-neighbour initialization using a CPU SciPy KD-tree.
- A standalone synthetic colour-fitting smoke test with real gradients. It does
  not call diffusion models or generate a 3D asset from an image.

CUDA retains its existing compiled rasterizer and nearest-neighbour extension;
these imports are lazy, so the Gaussian core no longer requires them on Mac.
CUDA execution has **not** been retested on NVIDIA hardware.

## Run the core tests

Use an existing Python environment containing PyTorch, NumPy and SciPy. Nothing
else in the original ML/GUI requirements is needed for these tests:

```sh
python -m unittest discover -s tests -v
python macos_smoke.py --device mps --output logs/macos-smoke
python macos_smoke.py --device cpu --output logs/cpu-smoke
```

The smoke test writes `before.ppm`, `target.ppm`, `after.ppm` and `summary.json`.
It exits unsuccessfully if the loss is non-finite or does not decrease. Explicit
`--device mps` fails rather than silently falling back to CPU on an unsupported
machine. The two MPS-specific tests skip on machines without Metal; the combined
training test also exercises MPS when available.

For a **new** environment, first ensure there is at least 15 GiB of free internal
SSD space, plus space for the environment. Keep virtualenvs on the internal SSD:

```sh
uv venv --python 3.10 ~/.venvs/repaint123
UV_LINK_MODE=copy uv pip install --python ~/.venvs/repaint123/bin/python -r requirements-macos-core.txt
~/.venvs/repaint123/bin/python -m unittest discover -s tests -v
```

These requirements cover only this milestone, **not** the complete application.
Do not install the CUDA extensions from the original README on macOS.

## Verified locally

Apple Silicon arm64, macOS 27.2.1, Python 3.10.18, PyTorch 2.7.1, NumPy 2.2.6,
SciPy 1.14.1; an existing environment was used without installing packages.

- 21 tests passed, including finite-difference checks, CPU/MPS output and gradient
  comparisons, analytic compositing, tiled/chunked rendering, fully culled views,
  and actual GaussianModel training/densification on CPU and MPS.
- Deterministic smoke test: 32 splats, 32×32 pixels, 20 colour-fitting steps.
  MPS loss: 0.0018578765 → 0.0000851649 (95.4% reduction), about 0.74 seconds for
  the optimisation loop. CPU: the same reduction, about 0.066 seconds.
- These tiny scenes are dispatch-overhead dominated: MPS is **not** faster here.
  This is correctness evidence, not an image-to-3D quality or performance claim.
- No model weights downloaded, no inference/provider calls, and no end-to-end
  generation test. CPU CI is separate from local MPS evidence.

## Limitations

`portable_gaussian.py` is a reference implementation built from PyTorch tensor
operations, **not a native Metal rasterizer kernel**. It is not expected to match
the CUDA backend's speed or pixels exactly. Visibility/depth ordering are discrete;
within a fixed ordering, gradients propagate through projection, covariance,
opacity and colour. Depth is opacity-weighted, not divided by accumulated alpha.

Tiling and chunking limit individual workspaces, but autograd retains work across
tiles. Large scenes can still consume substantial memory. The upstream defaults
(5,000 initial splats, 512px training renders, densification) have not been
benchmarked here. Start with the small smoke test; the two-minute upstream claim
does not apply to this port.

Mesh extraction and PLY serialization are lazy optional operations. Their
additional dependencies are not installed by the core requirements and their
execution has not been validated on Mac.

## Remaining work, in dependency order

1. Replace CUDA `nvdiffrast` with a tested differentiable mesh rendering path,
   including texture sampling/baking and eventual self-contained GLB export.
2. Port `main.py` orchestration: CUDA timing/seeding, background tensors, optional
   headless GUI imports, the absent local `grid_put` module, and guidance setup.
3. Port the refinement application. `main2.py` currently connects to a debugger
   at import, unconditionally imports PyTorch3D, and references private
   `/data/aigc/...` diffusion checkpoints and a local InternVL caption model.
   Replace these with explicit model inputs and a testable, reproducible setup;
   don't silently remove progressive repainting and call it Repaint123.
4. Check guidance/custom diffusion APIs against a pinned modern environment;
   replace private checkpoint paths (also in `guidance/zero123_utils.py`), check
   weight availability/licences and avoid unreviewed remote model code execution.
5. After storage/dependencies are ready, validate one rights-cleared input image
   through both stages on real MPS: finite optimisation, several rendered views,
   successful mesh export and an independently parsed GLB. Then measure runtime,
   peak memory and visual quality. Tests without weights cannot establish this.

## Licensing

The fork preserves upstream licences. The root MIT badge does not erase the
non-commercial restrictions in `LICENSE_GAUSSIAN_SPLATTING.md` and relevant
upstream code/dependencies. This port does not grant commercial clearance. Model
weights and input/output asset rights also require separate review.
