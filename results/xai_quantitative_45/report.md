# First BRISC2025 quantitative XAI localization study

45 strict-test images (15 per tumor class); independently hash-selected before CAM computation. 45 validation images from the validation half of val_cal; calibration half excluded. No image excluded for classification error, CAM appearance, or localization score.

Primary common threshold **0.4**, selected only on validation pooled mean Dice across both methods and balanced classes. Grid 0.2/0.4/0.6/0.8 fixed before validation; all test thresholds retained.

Both methods explain the annotated tumor-class logit on enc3, including classification errors. Original library algorithms and per-image normalized outputs; CAM >= threshold. Reference: supplied tumor mask, nearest resize to 256x256, >127.5. Dice=2|CAM intersect mask|/(|CAM|+|mask|); IoU=intersection/union; no smoothing or morphology.

## All thresholds, test image means

| label | method | threshold | n | dice_mean | dice_std | iou_mean | iou_std |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ALL | gradcam | 0.2000 | 45 | 0.1093 | 0.1630 | 0.0667 | 0.1063 |
| ALL | gradcam | 0.4000 | 45 | 0.1538 | 0.2161 | 0.1002 | 0.1484 |
| ALL | gradcam | 0.6000 | 45 | 0.1378 | 0.1964 | 0.0875 | 0.1311 |
| ALL | gradcam | 0.8000 | 45 | 0.0717 | 0.1533 | 0.0461 | 0.1159 |
| ALL | hirescam | 0.2000 | 45 | 0.2213 | 0.2676 | 0.1548 | 0.2082 |
| ALL | hirescam | 0.4000 | 45 | 0.2255 | 0.2417 | 0.1506 | 0.1775 |
| ALL | hirescam | 0.6000 | 45 | 0.1371 | 0.1670 | 0.0833 | 0.1119 |
| ALL | hirescam | 0.8000 | 45 | 0.0488 | 0.0854 | 0.0272 | 0.0518 |

## By class at validation-locked primary threshold

| label | method | threshold | n | dice_mean | dice_std | iou_mean | iou_std |
| --- | --- | --- | --- | --- | --- | --- | --- |
| glioma | gradcam | 0.4000 | 15 | 0.1001 | 0.1576 | 0.0605 | 0.1012 |
| glioma | hirescam | 0.4000 | 15 | 0.2471 | 0.2769 | 0.1714 | 0.2083 |
| meningioma | gradcam | 0.4000 | 15 | 0.3613 | 0.2177 | 0.2402 | 0.1598 |
| meningioma | hirescam | 0.4000 | 15 | 0.3239 | 0.2375 | 0.2166 | 0.1781 |
| pituitary | gradcam | 0.4000 | 15 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| pituitary | hirescam | 0.4000 | 15 | 0.1056 | 0.1558 | 0.0636 | 0.1035 |

Standard deviations above are sample SD across images, not confidence intervals. Overall means weight the three classes equally because the cohort is balanced.

## Paired outcomes at every threshold

| threshold | hires_better | hires_worse | tie |
| --- | --- | --- | --- |
| 0.2000 | 33 | 7 | 5 |
| 0.4000 | 22 | 14 | 9 |
| 0.6000 | 13 | 16 | 16 |
| 0.8000 | 9 | 17 | 19 |

## All primary-threshold cases worse for HiResCAM

| filename | label | dice_gradcam | dice_hirescam | iou_gradcam | iou_hirescam | dice_delta_hires_minus_grad |
| --- | --- | --- | --- | --- | --- | --- |
| brisc2025_train_02161_me_sa_t1.jpg | meningioma | 0.4821 | 0.0847 | 0.3176 | 0.0442 | -0.3974 |
| brisc2025_train_02134_me_sa_t1.jpg | meningioma | 0.6783 | 0.2969 | 0.5132 | 0.1744 | -0.3813 |
| brisc2025_train_00071_gl_ax_t1.jpg | glioma | 0.5022 | 0.2985 | 0.3353 | 0.1755 | -0.2037 |
| brisc2025_train_01778_me_co_t1.jpg | meningioma | 0.5121 | 0.3732 | 0.3441 | 0.2294 | -0.1388 |
| brisc2025_train_00524_gl_co_t1.jpg | glioma | 0.1013 | 0.0000 | 0.0533 | 0.0000 | -0.1013 |
| brisc2025_train_01741_me_co_t1.jpg | meningioma | 0.3701 | 0.2912 | 0.2271 | 0.1704 | -0.0789 |
| brisc2025_train_00069_gl_ax_t1.jpg | glioma | 0.0776 | 0.0000 | 0.0404 | 0.0000 | -0.0776 |
| brisc2025_train_02417_me_sa_t1.jpg | meningioma | 0.4386 | 0.3659 | 0.2809 | 0.2239 | -0.0727 |
| brisc2025_train_02144_me_sa_t1.jpg | meningioma | 0.0564 | 0.0000 | 0.0290 | 0.0000 | -0.0564 |
| brisc2025_test_00504_me_sa_t1.jpg | meningioma | 0.0391 | 0.0000 | 0.0199 | 0.0000 | -0.0391 |
| brisc2025_train_01780_me_co_t1.jpg | meningioma | 0.2141 | 0.1869 | 0.1199 | 0.1031 | -0.0273 |
| brisc2025_test_00303_me_ax_t1.jpg | meningioma | 0.6057 | 0.5802 | 0.4345 | 0.4087 | -0.0255 |
| brisc2025_train_02469_me_sa_t1.jpg | meningioma | 0.4704 | 0.4629 | 0.3076 | 0.3012 | -0.0075 |
| brisc2025_test_00080_gl_ax_t1.jpg | glioma | 0.0222 | 0.0166 | 0.0112 | 0.0083 | -0.0057 |

All adverse cases at all thresholds are retained in hirescam_worse_all_thresholds.csv. adverse_cases.png illustrates up to three largest primary-threshold Dice regressions; this display selection does not change the test cohort or threshold.

## Diagnostics and preservation

Mean active-channel cancellation C across test images: 0.604711. Mean normalized-map MAE: 0.091242. Mean raw-map MAE: 0.00604184. Per-image exact preservation checks: {'classification_logits_identical': True, 'segmentation_logits_identical': True, 'weights_and_buffers_identical': True, 'gradients_identical': True}.

P=sum positive gradients; N=sum negative magnitudes; C=1-|P-N|/(P+N). Inactive channels excluded from mean C. Full signed gradients, per-channel P/N/C, raw/final CAMs and references are saved per image. Cancellation and map differences are descriptive diagnostics.

## Scope and limits

These Dice/IoU scores measure overlap of classification XAI maps with tumor annotations. They are not scores of the segmentation decoder. Decoder logits are only checked for preservation. Mask overlap does not prove explanation faithfulness; attention to context can be used by a classifier. This is a small image-level sample; pHash groups are not verified patients and no inferential significance or general improvement is established. Model selection historically used val_cal; the earlier four-image pilot was already observed. No retraining or CAM formula changes.

## References

- [HiResCAM paper](https://arxiv.org/abs/2011.08891)
- [Library implementation](https://github.com/jacobgil/pytorch-grad-cam)


## Final artifact audit and observed limitations

All 720 validation/test score rows were independently recalculated from saved
CAM arrays and reference masks using TP/FP/FN counts. All 32 test summary rows
were checked against the per-image CSV. The validation lock remained unchanged;
one identical model state hash was observed before and after all 90 comparisons.
The 45 test images represent 33 pHash groups; validation represents 40 groups,
with no selected group shared across splits. These groups are not patient IDs.

At the validation-locked threshold 0.4, HiResCAM has higher mean overlap overall,
but lower mean Dice on meningioma (0.3239 versus 0.3613). It wins on 22 images,
loses on 14, and ties on 9. At thresholds 0.6 and 0.8, its overall mean Dice and
IoU are lower. These results do not establish a threshold-independent improvement
or a gain in explanation faithfulness.

Grad-CAM Dice/IoU are zero on all 15 pituitary images at threshold 0.4: the
thresholded CAM does not intersect the tumor reference. This is not an empty-CAM
artifact: none of the 90 final test heatmaps is identically zero. The maps and
annotated references are retained for inspection.

Software validation: 25 passed, 3 pre-existing Streamlit interface tests
excluded because Streamlit is not installed. No UI code was modified.
