"""Locked validation/test study of classification CAM localization, on CPU."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch

from ..data import CLASS_NAMES, PLANE_CODES, development_splits, load_manifest, preprocess
from .cams import compare, state_fingerprint
from .loading import file_sha256, load_model
from .metrics import localization_overlap

TUMOR_CLASSES = CLASS_NAMES[:3]
METHODS = ('gradcam', 'hirescam')
THRESHOLDS = (0.2, 0.4, 0.6, 0.8)
SOURCE_FILES = ('brisc_mri/model.py', 'brisc_mri/data.py', 'brisc_mri/xai/cams.py',
                'brisc_mri/xai/loading.py', 'brisc_mri/xai/metrics.py', __file__)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def select_cohort(frame, count=15, seed=42):
    """Stable hash-ranked sample; does not read predictions, images, or CAMs."""
    selected = []
    for label in TUMOR_CLASSES:
        pool = frame[frame.tumor_label.eq(label)].copy()
        if len(pool) < count:
            raise ValueError(f'Not enough {label} images for {count} selections.')
        pool['_rank'] = pool.image_path.map(
            lambda p: hashlib.sha256(f'{seed}:{Path(p).name}'.encode()).hexdigest())
        selected.append(pool.sort_values(['_rank', 'image_path']).head(count))
    return pd.concat(selected, ignore_index=True).drop(columns='_rank')


def load_reference(image_path, mask_path):
    with Image.open(image_path) as image, Image.open(mask_path) as mask:
        if image.size != mask.size:
            raise ValueError(f'Unaligned image/mask dimensions: {image_path}')
        reference = np.asarray(mask.convert('L').resize((256, 256), Image.Resampling.NEAREST)) > 127.5
    if not reference.any():
        raise ValueError(f'Empty tumor mask; abort rather than replace selected image: {mask_path}')
    return reference


def prepare(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError('Use a new output directory; existing study will not be overwritten.')
    frame = load_manifest(args.manifest, data_root=args.data_root.resolve())
    _, validation, calibration, test = development_splits(frame, seed=42)
    samples = []
    for split, pool in [('validation', validation), ('test', test)]:
        for _, row in select_cohort(pool).iterrows():
            image_hash = file_sha256(row.image_path)
            if row.sha256 and image_hash != row.sha256:
                raise ValueError(f'Manifest/image checksum mismatch: {row.image_path}')
            mask = load_reference(row.image_path, row.mask_path)
            samples.append({
                'split': split, 'filename': Path(row.image_path).name,
                'image_path': row.image_path, 'mask_path': row.mask_path,
                'label': row.tumor_label, 'plane': row.plane_code,
                'similarity_group': str(row.pseudo_patient_id),
                'image_sha256': image_hash, 'mask_sha256': file_sha256(row.mask_path),
                'reference_pixels': int(mask.sum()),
            })
    protocol = {
        'seed': 42, 'threads': args.threads, 'layer': 'enc3', 'images_per_class_per_split': 15,
        'selection': 'Lowest SHA256(seed:filename) ranks within each class; no prediction/CAM filtering.',
        'validation': 'Validation half of val_cal from development_splits(seed=42); calibration half excluded.',
        'calibration_images_excluded': len(calibration),
        'threshold_candidates': THRESHOLDS,
        'primary_threshold_rule': 'Maximum validation mean Dice pooled equally across classes and both methods; ties choose lower threshold. Same threshold for both methods; all candidates retained on test.',
        'target': 'Ground-truth tumor class logit for both methods, including misclassified images.',
        'preprocessing': 'Original grayscale x3, bilinear resize 256x256, ImageNet normalization.',
        'reference': 'Supplied mask, nearest resize 256x256, grayscale >127.5. No morphology.',
        'cam': 'Unmodified grad-cam 1.5.5, native ReLU/resize/per-image normalization; no smoothing. Binary CAM >= threshold.',
        'metrics': 'Per-image XAI Dice/IoU; macro means over images. No segmentation decoder scores.',
        'checkpoint': str(args.checkpoint.resolve()), 'checkpoint_sha256': file_sha256(args.checkpoint),
        'manifest_sha256': file_sha256(args.manifest),
        'source_sha256': {str(Path(p).resolve().relative_to(Path.cwd())): file_sha256(p) for p in SOURCE_FILES},
        'versions': {p: importlib.metadata.version(p) for p in ('torch', 'torchvision', 'grad-cam', 'numpy', 'pandas', 'Pillow', 'scikit-learn')},
        'limitations': ['Small image-level cohort; pHash groups are not verified patients.',
                        'Validation was historically available for model selection; this is not new external validation.',
                        'Tumor-mask overlap does not establish explanation faithfulness or clinical utility.',
                        'Earlier four-image pilot existed; this cohort is selected independently of its CAM scores.'],
    }
    write_json(output / 'protocol.json', protocol)
    write_json(output / 'selection.json', samples)
    print('Prepared: 45 validation and 45 strict-test images; protocol written before any CAM.', flush=True)


def verify_provenance(output):
    protocol = read_json(output / 'protocol.json')
    if file_sha256(protocol['checkpoint']) != protocol['checkpoint_sha256']:
        raise ValueError('Checkpoint changed since protocol preparation.')
    for path, expected in protocol['source_sha256'].items():
        if file_sha256(path) != expected:
            raise ValueError(f'Source changed since protocol preparation: {path}')
    for package, expected in protocol['versions'].items():
        if importlib.metadata.version(package) != expected:
            raise ValueError(f'Environment changed since preparation: {package}')
    return protocol


def choose_threshold(validation_scores, thresholds):
    """Only validation records accepted; no access to test masks/scores."""
    if set(validation_scores.split) != {'validation'}:
        raise ValueError('Threshold selection accepts validation only.')
    expected_groups = pd.MultiIndex.from_product([TUMOR_CLASSES, METHODS, thresholds])
    counts = validation_scores.groupby(['label', 'method', 'threshold']).size().reindex(expected_groups)
    if counts.isna().any() or counts.nunique() != 1:
        raise ValueError('Validation must be complete and balanced across classes, methods and thresholds.')
    scores = validation_scores.groupby('threshold').dice.mean()
    return float(sorted(thresholds, key=lambda t: (-scores.loc[t], t))[0])


def run_split(output, split):
    protocol = verify_provenance(output)
    if (output / f'{split}_scores.csv').exists():
        raise FileExistsError(f'{split} has already run; use a new study directory to rerun.')
    if split == 'test':
        lock = read_json(output / 'threshold_lock.json')
        for filename in ('protocol.json', 'selection.json', 'validation_scores.csv'):
            if file_sha256(output / filename) != lock['sha256'][filename]:
                raise ValueError(f'Validation lock mismatch: {filename}')
        print(f"Test starts with validation-locked primary threshold {lock['primary_threshold']}", flush=True)
    samples = [s for s in read_json(output / 'selection.json') if s['split'] == split]
    model = load_model(protocol['checkpoint'])
    initial_state = state_fingerprint(model)
    scores, diagnostics = [], []
    for index, sample in enumerate(samples, 1):
        for field in ('image', 'mask'):
            if file_sha256(sample[f'{field}_path']) != sample[f'{field}_sha256']:
                raise ValueError(f'Selected {field} changed: {sample["filename"]}')
        reference = load_reference(sample['image_path'], sample['mask_path'])
        with Image.open(sample['image_path']) as image:
            tensor = preprocess(image).unsqueeze(0)
        report, arrays = compare(model, tensor, PLANE_CODES.index(sample['plane']),
                                 CLASS_NAMES.index(sample['label']), layers=('enc3',))
        if report['layers']['enc3']['activation_shape'] != [1, 256, 16, 16]:
            raise ValueError('Unexpected enc3 shape.')
        folder = output / split / Path(sample['filename']).stem
        folder.mkdir(parents=True, exist_ok=True)
        # Preserve signed gradients, P/N/C, and CAMs; decoder output is checked
        # by compare(), but deliberately not scored as an XAI heatmap.
        saved = {k: v for k, v in arrays.items() if k != 'segmentation_logits'}
        np.savez_compressed(folder / 'arrays.npz', reference=reference, **saved)
        write_json(folder / 'report.json', report)
        common = {k: sample[k] for k in ('split', 'filename', 'label', 'plane', 'similarity_group')}
        common['predicted_class'] = CLASS_NAMES[int(arrays['classification_logits'].argmax())]
        layer = report['layers']['enc3']
        diagnostic = {**common, **layer['compensation'], **report['preservation'],
                      'gradients_identical': layer['gradients_identical']}
        for kind in ('raw', 'normalized'):
            for key in ('mean_absolute_difference', 'max_absolute_difference', 'rmse'):
                diagnostic[f'{kind}_{key}'] = layer[f'{kind}_difference'][key]
        diagnostics.append(diagnostic)
        for method in METHODS:
            heatmap = arrays[f'enc3_{method}_normalized'][0]
            for threshold in protocol['threshold_candidates']:
                scores.append({**common, 'method': method, 'threshold': threshold,
                               'empty_cam': not bool(np.any(heatmap)),
                               **localization_overlap(heatmap, reference, threshold)})
        print(f'{split} {index}/{len(samples)}: {sample["filename"]}', flush=True)
    if state_fingerprint(model) != initial_state:
        raise RuntimeError('Study changed model state.')
    pd.DataFrame(scores).to_csv(output / f'{split}_scores.csv', index=False)
    pd.DataFrame(diagnostics).to_csv(output / f'{split}_diagnostics.csv', index=False)
    if split == 'validation':
        chosen = choose_threshold(pd.DataFrame(scores), protocol['threshold_candidates'])
        write_json(output / 'threshold_lock.json', {
            'primary_threshold': chosen, 'rule': protocol['primary_threshold_rule'],
            'validation_mean_dice': {str(t): float(pd.DataFrame(scores).query('threshold == @t').dice.mean())
                                     for t in protocol['threshold_candidates']},
            'sha256': {f: file_sha256(output / f) for f in ('protocol.json', 'selection.json', 'validation_scores.csv')},
        })
        print(f'Primary threshold locked from validation only: {chosen}', flush=True)


def summary_table(scores):
    all_rows = pd.concat([scores, scores.assign(label='ALL')], ignore_index=True)
    return all_rows.groupby(['label', 'method', 'threshold']).agg(
        n=('filename', 'size'), dice_mean=('dice', 'mean'), dice_std=('dice', 'std'),
        iou_mean=('iou', 'mean'), iou_std=('iou', 'std')).reset_index()


def paired_table(scores):
    keys = ['split', 'filename', 'label', 'plane', 'similarity_group', 'predicted_class', 'threshold']
    pairs = scores.pivot(index=keys, columns='method', values=['dice', 'iou']).reset_index()
    pairs.columns = ['_'.join(filter(None, col)) for col in pairs.columns]
    for metric in ('dice', 'iou'):
        pairs[f'{metric}_delta_hires_minus_grad'] = pairs[f'{metric}_hirescam'] - pairs[f'{metric}_gradcam']
    delta = pairs.dice_delta_hires_minus_grad
    pairs['outcome'] = np.where(delta > 1e-12, 'hires_better', np.where(delta < -1e-12, 'hires_worse', 'tie'))
    return pairs


def markdown_table(frame):
    # No optional tabulate dependency.
    format_value = lambda v: f'{v:.4f}' if isinstance(v, (float, np.floating)) else str(v)
    return '\n'.join(['| ' + ' | '.join(frame.columns) + ' |',
                      '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |'] +
                     ['| ' + ' | '.join(map(format_value, row)) + ' |' for row in frame.itertuples(index=False, name=None)])


def adverse_figure(output, worse, threshold):
    if worse.empty:
        return
    from matplotlib.figure import Figure
    selection = {s['filename']: s for s in read_json(output / 'selection.json') if s['split'] == 'test'}
    examples = worse.sort_values(['dice_delta_hires_minus_grad', 'filename']).head(3)
    figure = Figure(figsize=(14, 4 * len(examples)), layout='constrained')
    axes = figure.subplots(len(examples), 4, squeeze=False)
    for row, (_, case) in enumerate(examples.iterrows()):
        sample = selection[case.filename]
        with Image.open(sample['image_path']) as opened:
            image = np.asarray(opened.convert('L').resize((256, 256), Image.Resampling.BILINEAR))
        with np.load(output / 'test' / Path(case.filename).stem / 'arrays.npz') as arrays:
            axes[row, 0].imshow(image, cmap='gray', vmin=0, vmax=255)
            axes[row, 0].set_title(f'{case.label} / {case.plane}\n{case.filename}', fontsize=8)
            axes[row, 1].imshow(arrays['reference'], cmap='gray', vmin=0, vmax=1)
            axes[row, 1].set_title('Annotated reference')
            for col, method in enumerate(METHODS, 2):
                axes[row, col].imshow(arrays[f'enc3_{method}_normalized'][0] >= threshold, cmap='gray', vmin=0, vmax=1)
                axes[row, col].set_title(f'{method} >= {threshold}\nDice {case[f"dice_{method}"]:.4f}; IoU {case[f"iou_{method}"]:.4f}')
        for axis in axes[row]:
            axis.axis('off')
    figure.suptitle('Three largest Dice regressions at the validation-locked threshold (descriptive examples)')
    figure.savefig(output / 'adverse_cases.png', dpi=140)


def summarize(output):
    scores = pd.read_csv(output / 'test_scores.csv')
    diagnostic = pd.read_csv(output / 'test_diagnostics.csv')
    primary = read_json(output / 'threshold_lock.json')['primary_threshold']
    summary = summary_table(scores)
    pairs = paired_table(scores)
    summary.to_csv(output / 'summary_by_method_class_threshold.csv', index=False)
    pairs.to_csv(output / 'paired_results.csv', index=False)
    worse = pairs[pairs.outcome.eq('hires_worse')].sort_values(['threshold', 'dice_delta_hires_minus_grad'])
    worse.to_csv(output / 'hirescam_worse_all_thresholds.csv', index=False)
    primary_pairs = pairs[pairs.threshold.eq(primary)]
    primary_worse = worse[worse.threshold.eq(primary)]
    primary_worse.to_csv(output / 'hirescam_worse_primary.csv', index=False)
    adverse_figure(output, primary_worse, primary)
    checks = ['classification_logits_identical', 'segmentation_logits_identical',
              'weights_and_buffers_identical', 'gradients_identical']
    outcomes = pairs.groupby(['threshold', 'outcome']).size().unstack(fill_value=0)
    overview = {
        'test_images': int(scores.filename.nunique()), 'primary_threshold': primary,
        'preservation': {key: bool(diagnostic[key].all()) for key in checks},
        'enc3_shape': [1, 256, 16, 16],
        'compensation_mean_over_images': float(diagnostic.mean_C_active.mean()),
        'compensation_mean_by_class': diagnostic.groupby('label').mean_C_active.mean().to_dict(),
        'mixed_sign_channels_min': int(diagnostic.mixed_sign_channels.min()),
        'mixed_sign_channels_max': int(diagnostic.mixed_sign_channels.max()),
        'normalized_map_mae_mean': float(diagnostic.normalized_mean_absolute_difference.mean()),
        'raw_map_mae_mean': float(diagnostic.raw_mean_absolute_difference.mean()),
        'primary_outcomes': primary_pairs.outcome.value_counts().to_dict(),
        'summary': summary.to_dict(orient='records'),
    }
    write_json(output / 'summary.json', overview)
    sections = [
        '# First BRISC2025 quantitative XAI localization study',
        '45 strict-test images (15 per tumor class); independently hash-selected before CAM computation. '
        '45 validation images from the validation half of val_cal; calibration half excluded. '
        'No image excluded for classification error, CAM appearance, or localization score.',
        f'Primary common threshold **{primary}**, selected only on validation pooled mean Dice across '
        'both methods and balanced classes. Grid 0.2/0.4/0.6/0.8 fixed before validation; all test thresholds retained.',
        'Both methods explain the annotated tumor-class logit on enc3, including classification errors. '
        'Original library algorithms and per-image normalized outputs; CAM >= threshold. '
        'Reference: supplied tumor mask, nearest resize to 256x256, >127.5. '
        'Dice=2|CAM intersect mask|/(|CAM|+|mask|); IoU=intersection/union; no smoothing or morphology.',
        '## All thresholds, test image means',
        markdown_table(summary[summary.label.eq('ALL')]),
        '## By class at validation-locked primary threshold',
        markdown_table(summary[summary.threshold.eq(primary) & summary.label.ne('ALL')]),
        'Standard deviations above are sample SD across images, not confidence intervals. '
        'Overall means weight the three classes equally because the cohort is balanced.',
        '## Paired outcomes at every threshold', markdown_table(outcomes.reset_index()),
        '## All primary-threshold cases worse for HiResCAM',
        markdown_table(primary_worse[['filename', 'label', 'dice_gradcam', 'dice_hirescam',
                                      'iou_gradcam', 'iou_hirescam', 'dice_delta_hires_minus_grad']]),
        'All adverse cases at all thresholds are retained in hirescam_worse_all_thresholds.csv. '
        'adverse_cases.png illustrates up to three largest primary-threshold Dice regressions; '
        'this display selection does not change the test cohort or threshold.',
        '## Diagnostics and preservation',
        f"Mean active-channel cancellation C across test images: {overview['compensation_mean_over_images']:.6f}. "
        f"Mean normalized-map MAE: {overview['normalized_map_mae_mean']:.6f}. "
        f"Mean raw-map MAE: {overview['raw_map_mae_mean']:.8f}. "
        f"Per-image exact preservation checks: {overview['preservation']}.",
        'P=sum positive gradients; N=sum negative magnitudes; C=1-|P-N|/(P+N). '
        'Inactive channels excluded from mean C. Full signed gradients, per-channel P/N/C, raw/final CAMs '
        'and references are saved per image. Cancellation and map differences are descriptive diagnostics.',
        '## Scope and limits',
        'These Dice/IoU scores measure overlap of classification XAI maps with tumor annotations. '
        'They are not scores of the segmentation decoder. Decoder logits are only checked for preservation. '
        'Mask overlap does not prove explanation faithfulness; attention to context can be used by a classifier. '
        'This is a small image-level sample; pHash groups are not verified patients and no inferential '
        'significance or general improvement is established. Model selection historically used val_cal; '
        'the earlier four-image pilot was already observed. No retraining or CAM formula changes.',
        '## References',
        '- [HiResCAM paper](https://arxiv.org/abs/2011.08891)\n'
        '- [Library implementation](https://github.com/jacobgil/pytorch-grad-cam)',
    ]
    (output / 'report.md').write_text('\n\n'.join(sections) + '\n', encoding='utf-8')
    print(markdown_table(summary[summary.label.eq('ALL')]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('prepare', 'validation', 'test', 'all'), default='all')
    parser.add_argument('--manifest', type=Path, default=Path('data/brisc2025_clean.csv'))
    parser.add_argument('--data-root', type=Path, default=Path('brisc2025'))
    parser.add_argument('--checkpoint', type=Path, default=Path('models/brisc2025_bundle.joblib'))
    parser.add_argument('--output', type=Path, default=Path('reports/xai_quantitative_45'))
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive.')
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    if args.stage in ('prepare', 'all'):
        prepare(args)
    if args.stage in ('validation', 'test'):
        protocol = read_json(args.output / 'protocol.json')
        if args.threads != protocol['threads']:
            parser.error('--threads must match the prepared protocol.')
    if args.stage in ('validation', 'all'):
        run_split(args.output, 'validation')
    if args.stage in ('test', 'all'):
        run_split(args.output, 'test')
        summarize(args.output)


if __name__ == '__main__':
    main()
