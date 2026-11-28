"""Localization arithmetic and protection against test-driven threshold choice."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip('pytorch_grad_cam')

from brisc_mri.xai.metrics import localization_overlap
from brisc_mri.xai.evaluate import (
    METHODS, THRESHOLDS, TUMOR_CLASSES, choose_threshold, paired_table,
    run_split, select_cohort, summary_table,
)


def test_localization_counts_threshold_boundary_and_empty_cam():
    reference = np.array([[True, True], [False, False]])
    cam = np.array([[.8, .6], [.6, .1]])
    result = localization_overlap(cam, reference, .6)
    assert result['intersection_pixels'] == 2
    assert result['predicted_pixels'] == 3
    assert result['reference_pixels'] == 2
    assert result['union_pixels'] == 3
    assert result['dice'] == pytest.approx(.8)
    assert result['iou'] == pytest.approx(2 / 3)
    zero = localization_overlap(np.zeros((2, 2)), reference, .2)
    assert zero['dice'] == zero['iou'] == 0
    empty = localization_overlap(np.zeros((2, 2)), np.zeros((2, 2), dtype=bool), .2)
    assert empty['dice'] == empty['iou'] == 1
    with pytest.raises(ValueError):
        localization_overlap(cam, reference, 0)
    with pytest.raises(ValueError):
        localization_overlap(cam, reference.astype(float), .2)
    with pytest.raises(ValueError):
        localization_overlap(cam * np.nan, reference, .2)


def test_cohort_selection_ignores_row_order_cam_quality_and_predictions():
    frame = pd.DataFrame([
        {'tumor_label': label, 'image_path': f'/dataset/{label}/{i}.jpg',
         'prediction': 'wrong', 'cam_quality': i}
        for label in TUMOR_CLASSES for i in range(30)
    ])
    chosen = select_cohort(frame)
    shuffled = frame.sample(frac=1, random_state=9).assign(prediction='correct', cam_quality=-999)
    assert chosen.image_path.tolist() == select_cohort(shuffled).image_path.tolist()
    assert chosen.groupby('tumor_label').size().to_dict() == {label: 15 for label in TUMOR_CLASSES}
    assert len(chosen.image_path.unique()) == 45


def balanced_scores():
    # The common threshold must be selected across both methods, not chosen
    # separately per image or method. Tied pooled optima choose the lower one.
    return pd.DataFrame([
        {'split': 'validation', 'filename': f'{label}.jpg', 'label': label,
         'method': method, 'threshold': t, 'dice': .9 if t in (.4, .6) else .1}
        for label in TUMOR_CLASSES for method in METHODS for t in THRESHOLDS
    ])


def test_threshold_is_validation_only_balanced_and_tie_rule_fixed():
    validation = balanced_scores()
    assert choose_threshold(validation, THRESHOLDS) == .4
    with pytest.raises(ValueError, match='validation only'):
        choose_threshold(validation.assign(split='test', dice=1.), THRESHOLDS)
    with pytest.raises(ValueError, match='complete and balanced'):
        choose_threshold(validation.iloc[1:], THRESHOLDS)


def test_paired_regressions_and_summary_keep_adverse_cases():
    rows = []
    for filename, a, b in [('worse', .8, .2), ('better', .1, .9), ('tie', 0., 0.)]:
        for method, value in zip(METHODS, (a, b)):
            rows.append(dict(split='test', filename=filename, label='glioma', plane='ax',
                             similarity_group=1, predicted_class='glioma', threshold=.4,
                             method=method, dice=value, iou=value / (2 - value)))
    scores = pd.DataFrame(rows)
    pairs = paired_table(scores).set_index('filename')
    assert pairs.loc['worse', 'outcome'] == 'hires_worse'
    assert pairs.loc['worse', 'dice_delta_hires_minus_grad'] == pytest.approx(-.6)
    assert pairs.loc['better', 'outcome'] == 'hires_better'
    assert pairs.loc['tie', 'outcome'] == 'tie'
    summary = summary_table(scores)
    assert summary.n.eq(3).all()
    assert summary.query("label == 'ALL' and method == 'gradcam'").dice_mean.item() == pytest.approx(.3)


def test_test_cannot_start_without_validation_lock(tmp_path, monkeypatch):
    import brisc_mri.xai.evaluate as evaluation
    monkeypatch.setattr(evaluation, 'verify_provenance', lambda _: {})
    # This fails before loading the model or touching test images.
    with pytest.raises(FileNotFoundError, match='threshold_lock'):
        run_split(tmp_path, 'test')
