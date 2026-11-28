"""Gradient diagnostics and thresholded XAI localization overlap."""
import numpy as np


def localization_overlap(heatmap, reference, threshold):
    """Dice/IoU of a library-normalized CAM >= threshold and a boolean mask.

    No smoothing, postprocessing, or epsilon. Both-empty masks score one;
    the tumor-only evaluation independently requires nonempty references.
    These are classification-CAM localization scores, not decoder scores.
    """
    cam, mask = np.asarray(heatmap), np.asarray(reference)
    if (cam.ndim != 2 or cam.shape != mask.shape or mask.dtype != np.bool_
            or not np.isfinite(cam).all() or np.any((cam < 0) | (cam > 1))):
        raise ValueError('Expected a finite normalized 2D CAM and matching boolean mask.')
    if not np.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError('Threshold must be in (0, 1].')
    predicted = cam >= threshold
    intersection = int((predicted & mask).sum())
    predicted_pixels, reference_pixels = int(predicted.sum()), int(mask.sum())
    total = predicted_pixels + reference_pixels
    union = total - intersection
    return {
        'dice': 2 * intersection / total if total else 1.,
        'iou': intersection / union if union else 1.,
        'intersection_pixels': intersection, 'union_pixels': union,
        'predicted_pixels': predicted_pixels, 'reference_pixels': reference_pixels,
    }


def gradient_compensation(gradients):
    """Return per-image, per-channel P, N, C for BCHW signed gradients.

    P and N are sums of positive gradients and negative magnitudes. C is
    1 - abs(P-N)/(P+N). Inactive channels have C=NaN, rather than maximal
    cancellation. Use float64 accumulation to reduce diagnostic roundoff.
    """
    g = np.asarray(gradients, dtype=np.float64)
    if g.ndim != 4 or not np.isfinite(g).all():
        raise ValueError('Expected finite BCHW gradients.')
    positive = np.maximum(g, 0).sum(axis=(2, 3))
    negative = np.maximum(-g, 0).sum(axis=(2, 3))
    mass = positive + negative
    active = mass > 0
    cancellation = np.full(mass.shape, np.nan)
    cancellation[active] = 1 - np.abs(positive[active] - negative[active]) / mass[active]
    return {'P': positive, 'N': negative, 'C': cancellation, 'active': active}


def compensation_summary(gradients, statistics):
    p, n, c, active = (statistics[k] for k in ('P', 'N', 'C', 'active'))
    mass = p + n
    total = float(mass.sum())
    g = np.asarray(gradients, dtype=np.float64)
    return {
        'active_channels': int(active.sum()),
        'inactive_channels': int((~active).sum()),
        'mixed_sign_channels': int(((p > 0) & (n > 0)).sum()),
        'mean_C_active': float(c[active].mean()) if active.any() else None,
        'mass_weighted_C': float((c[active] * mass[active]).sum() / total) if total else None,
        'max_spatial_gradient_deviation': float(np.abs(g - g.mean((2, 3), keepdims=True)).max()),
    }


def map_difference(first, second, atol=1e-6, rtol=1e-5):
    a, b = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Maps must have matching shapes and finite values.')
    difference = a - b
    return {
        'mean_absolute_difference': float(np.abs(difference).mean()),
        'max_absolute_difference': float(np.abs(difference).max()),
        'rmse': float(np.sqrt(np.mean(difference ** 2))),
        'max_absolute_map_value': float(max(np.abs(a).max(), np.abs(b).max())),
        'allclose': bool(np.allclose(a, b, atol=atol, rtol=rtol)),
        'atol': atol, 'rtol': rtol,
    }
