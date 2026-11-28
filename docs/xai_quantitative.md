# First quantitative classification-XAI localization study

This CPU study uses the existing trained BRISC model and the original
`grad-cam==1.5.5` implementations through the phase-one observation adapter.
No training, smoothing, formula change, or segmentation decoder evaluation.

## Protocol fixed before evaluation

- Test: 45 tumor-positive images from `strict_protocol=test`, 15 per class.
  Splits come from the derived strict manifest, not the `train`/`test` words
  in original filenames or dataset folders. Strict splitting reassigned images.
- Validation: 45 tumor-positive images, 15 per class, from the validation half
  returned by `development_splits(seed=42)`. Its calibration half is excluded.
- Selection: within each class, rank filenames by SHA256(`42:filename`) and
  take the first 15. No selection by model prediction, CAM appearance, tumor
  size, or localization score. Masks are required by the original manifest;
  an empty or misaligned selected reference aborts the run instead of replacing
  that image. All image hashes and selected mask hashes are recorded.
- Target: the annotated tumor-class pre-softmax logit for both methods,
  including misclassifications. This evaluates class-conditional localization,
  not necessarily the explanation of the predicted class. Predictions are
  recorded and never used for filtering.
- Layer: `enc3`, expected `[1,256,16,16]`. CAMs are the library's unchanged
  ReLU/resized/per-image normalized 256x256 outputs. No morphology or largest
  component filtering. Preprocessing matches the original training package.
- Reference: supplied tumor annotation, grayscale, nearest-neighbor resize
  to 256x256, pixel value >127.5 (equivalent to training tensor >0.5).
- Candidate thresholds: **0.2, 0.4, 0.6, 0.8**, fixed before validation.
  Binary prediction is `normalized_CAM >= threshold`.
- Validation selects a **common primary threshold**, maximizing mean Dice
  across both methods and equally represented classes. Ties choose the lower
  threshold. All four thresholds are retained on test; no test-driven choice.
- Dice = 2*intersection/(predicted pixels + reference pixels).
  IoU = intersection/union. No epsilon. Empty CAM with nonempty tumor scores 0.
  Empty references are rejected, so the both-empty convention is not used.
- Summary: per-image macro means and sample SD, per method/class/threshold.
  Paired outcomes use HiResCAM minus Grad-CAM Dice (tolerance 1e-12).
  On the same nonempty reference, Dice and IoU rankings agree.

This is overlap between **classification CAMs and tumor annotations**, not
segmentation performance. The decoder's logits are only checked for exact
preservation, together with classification logits and all weights/buffers.
P/N/C remain descriptive cancellation diagnostics, not fidelity scores.

## Run from repository root (PowerShell)

Use the existing `.venv` from [the prototype](xai_prototype.md). Prepare writes
the cohort, protocol, source/environment hashes before computing any CAM.

```powershell
.\.venv\Scripts\python.exe -m brisc_mri.xai.evaluate --stage prepare --output reports/xai_quantitative_45
.\.venv\Scripts\python.exe -m brisc_mri.xai.evaluate --stage validation --output reports/xai_quantitative_45
.\.venv\Scripts\python.exe -m brisc_mri.xai.evaluate --stage test --output reports/xai_quantitative_45
```

For a fresh reproduction use a different output directory, e.g.:

```powershell
.\.venv\Scripts\python.exe -m brisc_mri.xai.evaluate --stage all --output reports/xai_quantitative_45_reproduction
```

Existing completed stages are not overwritten. `--data-root`, `--manifest`
and `--checkpoint` can be supplied at preparation; later stages use recorded
inputs. `--threads` defaults to 2 and must match preparation. Test execution
requires the validation threshold lock, which binds the selection, protocol,
and validation scores using SHA256. Modified source, checkpoint, environment,
or selected files are rejected. CPU deterministic algorithms are enabled.

## Artifacts

- `protocol.json`, `selection.json`: pre-evaluation decisions and 90 selected inputs.
- `validation_scores.csv`, `threshold_lock.json`: calibration of the common
  threshold using validation only; no decoder metrics.
- `test_scores.csv`: 360 rows = 45 images x 2 methods x 4 thresholds, with
  Dice, IoU, intersection, union, predicted/reference areas, and prediction.
- `test_diagnostics.csv`: 45 rows of P/N/C summaries, signed/mixed-channel
  counts, raw/final map differences, and exact preservation checks.
- `summary_by_method_class_threshold.csv`: means, sample SD and counts;
  `ALL` averages 45 images, each class averages 15.
- `paired_results.csv`: 180 paired comparisons; adverse cases retained in
  `hirescam_worse_all_thresholds.csv` and `hirescam_worse_primary.csv`.
- `adverse_cases.png`: up to three largest primary-threshold Dice regressions,
  displayed after evaluation without changing the cohort or threshold.
- `summary.json`, `report.md`: measured results and interpretation limits.
- `validation/<stem>/` and `test/<stem>/`: report plus NPZ containing native
  signed CAMs, final CAMs, full signed gradients, per-channel P/N/C and active
  flags, boolean reference, and classification logits. Segmentation logits
  are checked but omitted from archives to avoid ambiguity with CAMs.

## Limits

45 images are exploratory, with pHash similarity groups rather than verified
patient identities. There is no statistical significance claim or external
validation. Historical model selection already used val_cal. The previous
four-image pilot was observed before this study, but its heatmaps/scores do
not determine the hash-ranked cohort. No repeat image or classification-error
filter is added after viewing results. Mask overlap alone cannot establish
whether an explanation faithfully reflects all information the classifier uses.
Intermediate-layer HiResCAM has no automatic final-layer fidelity guarantee.

References: [HiResCAM](https://arxiv.org/abs/2011.08891),
[library](https://github.com/jacobgil/pytorch-grad-cam).

## Software checks executed

The five added tests verify exact overlap counts and boundary behavior,
empty-map scores, deterministic selection independent of predictions/CAM
quality, validation-only threshold selection and its tie rule, preservation
of adverse paired cases, and refusal to start test without a validation lock.

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
.\.venv\Scripts\python.exe -m pytest -q -k 'not interface'
```

Actual result: **25 passed, 3 deselected in 101.01 seconds**. This includes the
five new tests and the existing original-algorithm/preservation checks. The
three pre-existing Streamlit interface tests are excluded because Streamlit is
not installed in this prototype environment. No UI code was changed.
