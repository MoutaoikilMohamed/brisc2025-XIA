# Grad-CAM / HiResCAM: phase-one prototype

The subsequent bounded 45-image quantitative study is documented separately in
[xai_quantitative.md](xai_quantitative.md).

This prototype reuses the original ResNet34 / FiLM / U-Net and existing weights.
There is no retraining, change to the original CAM formulas, Streamlit change,
advanced metric, or dataset evaluation pipeline.

## Environment (PowerShell, Python 3.11)

For a fresh environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install grad-cam==1.5.5 "pandas>=2,<3" "joblib>=1.3,<2" "pytest>=8,<10"
```

The session environment was created using `--system-site-packages` to reuse the
already-installed CPU PyTorch. Additional packages are installed inside `.venv`.
The optional `xai` extra pins the distribution `grad-cam==1.5.5`; its Python
import name is `pytorch_grad_cam`. The prototype runs on CPU.
The minimal commands above run from the repository root and do not install
Streamlit. For the complete project's declared dependencies, the optional
package installation is `python -m pip install -e ".[dev,xai]"`.

## Run

From the repository root, the following uses the supplied trained weights and
one seeded random grayscale input. **This input is not an MRI or medical data.**

```powershell
.\.venv\Scripts\python.exe -m brisc_mri.xai.compare --synthetic --seed 42 --plane ax --output reports/xai_prototype
```

For an actual individual MRI, with the correct anatomical plane:

```powershell
.\.venv\Scripts\python.exe -m brisc_mri.xai.compare --image "path/to/mri.jpg" --plane ax --target predicted --output reports/xai_mri
```

Other planes are `co` and `sa`. Targets are `predicted`, `glioma`, `meningioma`,
`pituitary`, and `no_tumor`. One class is selected once and used by both methods
on both layers. `--checkpoint` accepts the existing `.joblib` bundle, a raw `.pt`
state dictionary, or a package checkpoint containing `model_state_dict`.
The default is `models/brisc2025_bundle.joblib`.

The original training preprocessing in `brisc_mri.data.preprocess` is used:
grayscale repeated over three channels, 256 x 256, ImageNet normalization.
Classification is explained using a pre-softmax logit. Both smoothing options
are disabled. Each layer is processed independently, without layer averaging.

## Outputs and checks

Each output directory contains:

- `report.json`: actual feature/gradient shapes, target, input provenance,
  dependency versions, file/state hashes, preservation checks and diagnostics.
- `arrays.npz`: raw signed CAMs, normalized library CAMs, signed gradients and
  per-channel P, N, C and active-channel masks; baseline class/segmentation logits.
- `input.png`: the input used for the run.
- `comparison.png`: input and the two normalized CAMs, one row per layer.

Read the channel diagnostics with NumPy, for example:

```python
import numpy as np
data = np.load('reports/xai_prototype/arrays.npz')
positive = data['enc3_P']  # [1, 256]
negative_magnitudes = data['enc3_N']
cancellation = data['enc3_C']
signed_gradients = data['enc3_gradients']  # [1, 256, 16, 16] for 256px inputs
```

P = sum(max(G, 0)); N = sum(max(-G, 0)); C = 1 - abs(P-N)/(P+N).
Sums are spatial and calculated separately for each channel. Channels with
zero gradient mass have C=NaN in NPZ and are excluded from active-channel
summaries. JSON uses null for summaries with no active channels. This is a
descriptive cancellation indicator, not a fidelity metric.

Raw map differences are measured before ReLU/normalization at native resolution.
Final map differences use the library's resized, normalized output. Reports
include MAE, RMSE, maximum absolute difference, map magnitude and the exact
allclose tolerances (atol=1e-6, rtol=1e-5). Normalization can amplify tiny raw
differences, so both representations must be examined.
The raw minimum/maximum and `zero_after_relu` flag distinguish an all-negative
raw CAM (displayed as a zero positive heatmap) from a missing gradient.

For a fixed plane, eval-mode FiLM followed by GAP + Linear makes each `enc4`
channel's class-logit gradient constant spatially. Grad-CAM and HiResCAM should
therefore agree; the CLI returns a failure if its equivalence checks fail.
`enc3` gradients may vary. Differences there are reported without asserting
that either method is better. HiResCAM's proof for a specific final-layer
architecture is not automatically a guarantee for an intermediate layer.

The adapter calls the complete original model and exposes classification logits
to CAM. Segmentation is still computed by the original forward. Deterministic
classification and segmentation logits are checked for exact equality before
and after CAM; all parameters and buffers are hashed before and after. Existing
module modes and parameter gradients are restored. MC-dropout remains part of
the existing inference interfaces; it is not used in this comparison.

## Executed synthetic run

An executed run with the supplied trained bundle, synthetic seed 42, axial plane,
and the automatically selected target `no_tumor` produced:

| Diagnostic | enc3 | enc4 |
| --- | ---: | ---: |
| Actual activation shape | [1, 256, 16, 16] | [1, 512, 8, 8] |
| Maximum raw CAM difference | 0.01387844 | 7.45058e-9 |
| Raw CAM mean absolute difference | 0.00352732 | 1.83354e-9 |
| Mean C over active channels | 0.412594 | 0 |
| Channels with both gradient signs | 254 / 256 | 0 / 512 |

Classification logits, segmentation logits, and the state hash were identical
before and after the comparison. At enc3, the raw Grad-CAM map was entirely
negative (maximum -0.00043787), explaining its black image after ReLU. These
results demonstrate prototype operation on random noise, not performance on MRI.
The corresponding local artifacts are in `reports/xai_prototype/` (Git-ignored).

## Tests

Tests can be executed with:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_xai.py -q
.\.venv\Scripts\python.exe -m pytest -q -k "not interface"
```

Synthetic tests check known signed cancellation, equality with the uninstrumented
library algorithms, actual BRISC shapes, enc4 equivalence on all three planes,
unchanged model predictions/weights/buffers, cleanup, frozen parameters, and
checkpoint loading. They are not medical validation. The new test module is
skipped when the optional CAM dependency is absent.
The three existing Streamlit interface tests require the full project install;
they are excluded by the second command. During this session the additional
UI dependency downloads (pydeck/Streamlit) were slow, so that additional
installation was interrupted.
The XAI dependencies themselves were installed successfully. No interface code
was changed. In an environment with Streamlit installed, `python -m pytest -q`
runs all tests including those three interface checks.

Executed results: the XAI module passed all 7 tests. The combined run excluding
the interface tests passed 20 tests, with 3 deselected (67.36 seconds). The 20
include the 7 XAI tests; these counts are not additive.

## References

- [HiResCAM paper](https://arxiv.org/abs/2011.08891): first posted 2020, revised 2021.
- [Original authors' implementation](https://github.com/rachellea/hirescam).
- [PyTorch CAM library](https://github.com/jacobgil/pytorch-grad-cam).

The recorded classes delegate to the library's `get_cam_image` method and copy
its returned raw maps; they do not replace the Grad-CAM or HiResCAM calculations.
