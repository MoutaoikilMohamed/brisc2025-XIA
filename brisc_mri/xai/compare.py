"""Single-input prototype: python -m brisc_mri.xai.compare --synthetic."""
import argparse
import importlib.metadata
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from ..data import CLASS_NAMES, PLANE_CODES, preprocess
from .cams import compare
from .loading import file_sha256, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--image', type=Path, help='Real MRI PNG/JPEG; uses training grayscale preprocessing.')
    source.add_argument('--synthetic', action='store_true', help='Seeded random grayscale image, NOT an MRI.')
    parser.add_argument('--checkpoint', type=Path, default=Path('models/brisc2025_bundle.joblib'))
    parser.add_argument('--plane', choices=PLANE_CODES, default='ax')
    parser.add_argument('--target', choices=('predicted',) + CLASS_NAMES, default='predicted')
    parser.add_argument('--layers', nargs='+', choices=('enc3', 'enc4'), default=['enc3', 'enc4'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--output', type=Path, default=Path('reports/xai_prototype'))
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive.')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if args.synthetic:
        image = Image.fromarray(np.random.default_rng(args.seed).integers(0, 256, (256, 256), dtype=np.uint8))
    else:
        with Image.open(args.image) as opened:
            image = opened.convert('L')
    model = load_model(args.checkpoint)
    target = None if args.target == 'predicted' else CLASS_NAMES.index(args.target)
    report, arrays = compare(model, preprocess(image).unsqueeze(0),
                             PLANE_CODES.index(args.plane), target, args.layers)
    report.update({
        'input_kind': 'synthetic_random_NOT_MRI' if args.synthetic else 'user_image',
        'input_path': str(args.image.resolve()) if args.image else None,
        'input_file_sha256': file_sha256(args.image) if args.image else None,
        'checkpoint': str(args.checkpoint.resolve()),
        'checkpoint_sha256': file_sha256(args.checkpoint),
        'target_class': CLASS_NAMES[report['target_index']],
        'plane_code': args.plane, 'seed': args.seed, 'threads': args.threads,
        'preprocessing': 'brisc_mri.data.preprocess: grayscale x3, 256px, ImageNet normalization',
        'versions': {name: importlib.metadata.version(name) for name in ('torch', 'torchvision', 'grad-cam', 'numpy')},
        'interpretation': 'Map differences and cancellation are descriptive; they do not establish improved faithfulness or localization.',
    })
    if 'enc4' in report['layers']:
        report['enc4_expected_equivalence_observed'] = all(
            report['layers']['enc4'][kind]['allclose']
            for kind in ('raw_difference', 'normalized_difference'))
    args.output.mkdir(parents=True, exist_ok=True)
    image.save(args.output / 'input.png')
    np.savez_compressed(args.output / 'arrays.npz', **arrays)
    # Minimal inspection figure; no UI or dataset evaluation pipeline.
    from matplotlib.figure import Figure
    figure = Figure(figsize=(10, 3 * len(args.layers)))
    axes = figure.subplots(len(args.layers), 3, squeeze=False)
    for row, layer in enumerate(args.layers):
        axes[row, 0].imshow(image.resize((256, 256), Image.Resampling.BILINEAR), cmap='gray', vmin=0, vmax=255)
        axes[row, 0].set_title('Synthetic input (NOT MRI)' if args.synthetic else 'Input MRI')
        for col, name in [(1, 'gradcam'), (2, 'hirescam')]:
            axes[row, col].imshow(arrays[f'{layer}_{name}_normalized'][0], cmap='magma', vmin=0, vmax=1)
            axes[row, col].set_title(f'{layer}: {name} / {report["target_class"]}')
        for axis in axes[row]:
            axis.axis('off')
    figure.tight_layout()
    figure.savefig(args.output / 'comparison.png', dpi=130)
    (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2, allow_nan=False))
    if report.get('enc4_expected_equivalence_observed') is False:
        raise SystemExit('enc4 equivalence check failed; inspect report and arrays before drawing conclusions.')


if __name__ == '__main__':
    main()
