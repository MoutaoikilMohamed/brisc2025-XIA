import numpy as np
import pytest
from scipy.stats import pearsonr, spearmanr

pytest.importorskip('pytorch_grad_cam')
from brisc_mri.xai.analyze_compensation import (
    channel_contributions, cluster_correlations, correlation, draw_cluster_indices,
)


def test_coefficients_match_scipy_with_ties_and_constants():
    x, y = [1, 2, 2, 4, 5], [3, 0, 0, -1, -2]
    assert correlation(x, y) == pytest.approx(pearsonr(x, y).statistic)
    assert correlation(x, y, True) == pytest.approx(spearmanr(x, y).statistic)
    assert np.isnan(correlation([1, 1, 1], [1, 2, 3]))


def test_bootstrap_retains_whole_clusters_and_duplicate_draws():
    groups = np.array(['a', 'a', 'b', 'c', 'c', 'c'])
    class FixedDraw:
        def choice(self, identifiers, size, replace):
            assert list(identifiers) == ['a', 'b', 'c'] and size == 3 and replace
            return ['c', 'a', 'c']
    np.testing.assert_array_equal(draw_cluster_indices(groups, FixedDraw()), [3, 4, 5, 0, 1, 3, 4, 5])


def test_bootstrap_seed_and_constant_draws_are_accounted_for():
    x, y, groups = np.array([0., 1., 2., 3.]), np.array([1., 1., 2., 4.]), ['a', 'a', 'b', 'c']
    first, draws = cluster_correlations(x, y, groups, repetitions=200)
    second, repeated = cluster_correlations(x, y, groups, repetitions=200)
    assert first == second
    np.testing.assert_array_equal(draws, repeated)
    assert all(r['valid_draws'] + r['undefined_draws'] == 200 for r in first)
    assert all(r['n_groups'] == 3 and r['n_observations'] == 4 for r in first)


def test_high_cancellation_does_not_imply_large_activation_weighted_terms():
    # Two perfectly compensated channels: only the second has active features.
    activations = np.array([[[0., 0.]], [[1., 1.]], [[1., 1.]]], dtype=np.float32)
    gradients = np.array([[[100., -100.]], [[1., -1.]], [[1., 1.]]], dtype=np.float32)
    rows, summary, maps = channel_contributions(activations, gradients)
    np.testing.assert_array_equal(rows.C, [1, 1, 0])
    np.testing.assert_array_equal(rows.hirescam_term_l1, [0, 2, 2])
    np.testing.assert_array_equal(rows.gradcam_term_l1, [0, 0, 2])
    assert summary['high_C_count'] == 2
    assert summary['high_C_hirescam_energy_share'] == .5
    assert summary['high_C_gradcam_energy_share'] == 0
    np.testing.assert_array_equal(maps['hirescam'], [[2., 0.]])
    np.testing.assert_array_equal(maps['gradcam'], [[1., 1.]])
    assert summary['hirescam_positive_map_relative_change_without_high_C'] == 1
