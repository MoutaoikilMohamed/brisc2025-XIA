"""Independent, read-only-source follow-up to the locked 45-MRI XAI study."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import rankdata
import scipy
import torch

from ..data import PLANE_CODES, preprocess
from .cams import state_fingerprint
from .evaluate import markdown_table, read_json, verify_provenance, write_json
from .loading import file_sha256, load_model
from .metrics import gradient_compensation


def correlation(x, y, ranked=False):
    """Descriptive coefficient only; no independence-based p-value."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or not np.isfinite([x, y]).all():
        raise ValueError('Expected matching finite vectors.')
    if ranked:
        x, y = rankdata(x), rankdata(y)  # average ranks for ties, recomputed each draw
    x, y = x - x.mean(), y - y.mean()
    denominator = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.dot(x, y) / denominator) if denominator else np.nan


def draw_cluster_indices(groups, rng):
    """Resample whole groups with replacement, retaining every member/multiplicity."""
    groups = np.asarray(groups).astype(str)
    identifiers = np.unique(groups)
    chosen = rng.choice(identifiers, size=len(identifiers), replace=True)
    return np.concatenate([np.flatnonzero(groups == group) for group in chosen])


def cluster_correlations(x, y, groups, repetitions=20000, seed=42):
    x, y, groups = np.asarray(x), np.asarray(y), np.asarray(groups).astype(str)
    if len(x) != len(groups) or len(np.unique(groups)) < 3 or repetitions < 100:
        raise ValueError('Need aligned data, at least three groups, and >=100 draws.')
    rng = np.random.default_rng(seed)
    draws = np.empty((repetitions, 2))
    for i in range(repetitions):
        indices = draw_cluster_indices(groups, rng)
        for j, ranked in enumerate((False, True)):
            draws[i, j] = correlation(x[indices], y[indices], ranked)
    records = []
    for j, name in enumerate(('Pearson', 'Spearman')):
        valid = draws[:, j][np.isfinite(draws[:, j])]
        if not len(valid):
            raise ValueError('All bootstrap correlations were undefined.')
        records.append({'coefficient': name, 'estimate': correlation(x, y, bool(j)),
                        'ci95_low': float(np.quantile(valid, .025)),
                        'ci95_high': float(np.quantile(valid, .975)),
                        'valid_draws': len(valid), 'undefined_draws': repetitions - len(valid),
                        'n_observations': len(x), 'n_groups': len(np.unique(groups))})
    return records, draws


def channel_contributions(activations, gradients, high_cutoff=.8):
    """Algebraic per-channel diagnostics of ORIGINAL raw CAM sums, not new CAMs.

    E_k = sum_ij |A_kij G_kij| measures activation-weighted HiResCAM term
    magnitude; it is not a fraction of the final map, due to cancellation and
    ReLU. Analogous quantities describe Grad-CAM and their channel difference.
    """
    a, g = np.asarray(activations), np.asarray(gradients)
    if a.ndim != 3 or a.shape != g.shape or not np.isfinite([a, g]).all():
        raise ValueError('Expected matching finite CHW activations and gradients.')
    stats = gradient_compensation(g[None])
    c, active = stats['C'][0], stats['active'][0]
    alpha = g.mean(axis=(1, 2))
    hr, gc = a * g, a * alpha[:, None, None]
    delta = hr - gc
    energies = {name: np.abs(terms.astype(np.float64)).sum(axis=(1, 2))
                for name, terms in [('hirescam', hr), ('gradcam', gc), ('difference', delta)]}
    high = active & (c >= high_cutoff)
    rows = {'channel': np.arange(len(c)), 'P': stats['P'][0], 'N': stats['N'][0],
            'C': c, 'active': active, 'high_compensation': high, 'alpha_gradcam': alpha,
            'activation_l1': np.abs(a.astype(float)).sum(axis=(1, 2))}
    summary = {'high_C_count': int(high.sum()), 'high_C_channel_fraction': float(high.mean()),
               'mean_C_recomputed': float(c[active].mean()) if active.any() else None}
    for method, energy in energies.items():
        total = float(energy.sum())
        rows[f'{method}_term_l1'] = energy
        rows[f'{method}_term_l1_share'] = energy / total if total else np.zeros_like(energy)
        summary[f'high_C_{method}_energy_share'] = float(energy[high].sum() / total) if total else None
        summary[f'C_weighted_by_{method}_energy'] = float(np.nansum(c * energy) / total) if total else None
    summary['C_vs_hirescam_energy_spearman'] = correlation(c[active], energies['hirescam'][active], True)
    for method, terms in [('hirescam', hr), ('gradcam', gc)]:
        full = np.maximum(terms.sum(axis=0), 0).astype(float)
        without = np.maximum(terms[~high].sum(axis=0), 0).astype(float)
        mass = float(full.sum())
        summary[f'{method}_positive_map_relative_change_without_high_C'] = (
            float(np.abs(full - without).sum() / mass) if mass else None)
    return pd.DataFrame(rows), summary, {'gradcam': gc.sum(axis=0), 'hirescam': hr.sum(axis=0)}


def capture_activations(model, image, plane):
    captured = []
    hook = model.enc3.register_forward_hook(lambda module, inputs, output: captured.append(output.detach().cpu().clone()))
    try:
        with torch.no_grad():
            logits, _ = model(image, torch.tensor([plane]))
    finally:
        hook.remove()
    if len(captured) != 1 or tuple(captured[0].shape) != (1, 256, 16, 16):
        raise ValueError('Unexpected activation capture.')
    return captured[0].numpy()[0], logits.numpy()


def inventory(root):
    return {str(p.relative_to(root)): file_sha256(p) for p in sorted(root.rglob('*')) if p.is_file()}


def make_figures(output, frame, correlations, channel_frame):
    from matplotlib.figure import Figure
    colors = {'glioma': '#3674b5', 'meningioma': '#c45b27', 'pituitary': '#3b9165'}
    fig = Figure(figsize=(11, 5), layout='constrained')
    axes = fig.subplots(1, 2)
    for label, group in frame.groupby('label'):
        axes[0].scatter(group.mean_C_active, group.dice_delta, c=colors[label], label=label,
                        s=30 + 10 * (group.group_size - 1), alpha=.8, edgecolors='white')
    cutoff = frame.C_high_image_cutoff.iloc[0]
    axes[0].axhline(0, color='black', lw=.8)
    axes[0].axvline(cutoff, color='gray', linestyle='--', label=f'C upper quartile: {cutoff:.3f}')
    axes[0].set(xlabel='Mean channel cancellation C per MRI', ylabel='Dice HiResCAM - Grad-CAM (threshold 0.4)',
                title='45 MRIs; larger markers = larger pHash groups')
    axes[0].legend(fontsize=8)
    axes[1].axis('off')
    main = correlations[correlations.analysis.eq('image_level_cluster_bootstrap')]
    lines = ['Whole-group bootstrap: 33 pHash groups', '20,000 draws; percentile 95% CI', '']
    for _, r in main.iterrows():
        lines.append(f'{r.coefficient}: {r.estimate:.3f} [{r.ci95_low:.3f}, {r.ci95_high:.3f}]')
    lines += ['', 'No image-independent p-values.', 'Group size is preserved in every draw.',
              'Class colors show possible class confounding.', 'Association does not establish causation.']
    axes[1].text(0, .9, '\n'.join(lines), va='top', fontsize=11)
    fig.savefig(output / 'compensation_vs_dice.png', dpi=150)
    fig.savefig(output / 'compensation_vs_dice.svg')

    fig = Figure(figsize=(12, 5), layout='constrained')
    axes = fig.subplots(1, 2)
    for label, group in frame.groupby('label'):
        axes[0].scatter(group.high_C_channel_fraction, group.high_C_hirescam_energy_share,
                        label=label, c=colors[label], alpha=.8)
    axes[0].plot([0, 1], [0, 1], '--', color='gray', lw=1)
    axes[0].set(xlabel='Fraction of channels with C >= 0.8', ylabel='Share of sum |activation * gradient|',
                title='High compensation versus activation-weighted term magnitude')
    axes[0].legend()
    axes[1].hist(channel_frame.loc[~channel_frame.high_compensation, 'hirescam_term_l1_share'],
                 bins=40, alpha=.65, density=True, label='C < 0.8 / inactive')
    axes[1].hist(channel_frame.loc[channel_frame.high_compensation, 'hirescam_term_l1_share'],
                 bins=40, alpha=.65, density=True, label='C >= 0.8')
    axes[1].set(xlabel='Per-channel share of HiResCAM absolute term magnitude', ylabel='Density',
                title='Descriptive only: channels/images are dependent')
    axes[1].legend()
    fig.savefig(output / 'channel_contributions.png', dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('reports/xai_quantitative_45'))
    parser.add_argument('--output', type=Path, default=Path('reports/xai_gap1_compensation'))
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if output.is_relative_to(source):
        parser.error('Output must be independent of the previous report directory.')
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error('Use a new, empty output directory.')
    original_inventory = inventory(source)
    protocol = verify_provenance(source)
    lock = read_json(source / 'threshold_lock.json')
    if lock['primary_threshold'] != .4:
        raise ValueError('This follow-up requires the existing primary threshold 0.4.')
    for name, expected in lock['sha256'].items():
        if file_sha256(source / name) != expected:
            raise ValueError(f'Broken original validation lock: {name}')
    selection = [s for s in read_json(source / 'selection.json') if s['split'] == 'test']
    pairs = pd.read_csv(source / 'paired_results.csv', dtype={'similarity_group': str})
    pairs = pairs[pairs.threshold.eq(.4)].copy()
    diagnostics = pd.read_csv(source / 'test_diagnostics.csv', dtype={'similarity_group': str})
    frame = pairs.merge(diagnostics, on=['filename', 'label', 'plane', 'similarity_group',
                                        'predicted_class', 'split'], validate='one_to_one')
    if len(frame) != 45 or set(frame.filename) != {s['filename'] for s in selection}:
        raise ValueError('Follow-up must retain exactly the original 45 test images.')
    frame['dice_delta'] = frame.dice_hirescam - frame.dice_gradcam
    if not np.allclose(frame.dice_delta, frame.dice_delta_hires_minus_grad, atol=1e-14, rtol=0):
        raise ValueError('Inconsistent archived Dice differences.')
    frame['group_size'] = frame.groupby('similarity_group').filename.transform('size')
    frame['C_high_image_cutoff'] = frame.mean_C_active.quantile(.75)
    frame['high_C_image'] = frame.mean_C_active >= frame.C_high_image_cutoff
    plan = {
        'source': str(source), 'primary_threshold_unchanged': .4,
        'C_image': 'Arithmetic mean of C_k over active channels, from archived signed gradients.',
        'high_C_image': 'Upper quartile of mean C; exploratory descriptive rule, not tuned to Dice.',
        'high_C_channel': 'C_k >= 0.8, fixed before channel contribution inspection.',
        'bootstrap': '20,000 whole-pHash-group draws with replacement; average ranks recomputed for Spearman; percentile 95% CI; seed 42.',
        'inference': 'No naive image-independent or channel-independent p-values. Bootstrap assumes groups independent.',
        'sensitivity': 'Equal-weight pHash-group means, leave-one-group-out, and descriptive class-specific coefficients.',
        'source_inventory_sha256': original_inventory,
        'script_sha256': file_sha256(__file__), 'scipy': scipy.__version__,
    }
    write_json(output / 'analysis_protocol.json', plan)
    torch.set_num_threads(protocol['threads'])
    torch.use_deterministic_algorithms(True)
    model = load_model(protocol['checkpoint'])
    initial_state = state_fingerprint(model)
    all_channels, contributions, activation_checks = [], [], []
    for index, sample in enumerate(selection, 1):
        if file_sha256(sample['image_path']) != sample['image_sha256']:
            raise ValueError('Original input changed.')
        with Image.open(sample['image_path']) as image:
            tensor = preprocess(image).unsqueeze(0)
        activation, logits = capture_activations(model, tensor, PLANE_CODES.index(sample['plane']))
        with np.load(source / 'test' / Path(sample['filename']).stem / 'arrays.npz') as archived:
            if not np.array_equal(logits, archived['classification_logits']):
                raise ValueError('Forward logits differ from original archive.')
            channels, summary, reconstructed = channel_contributions(activation, archived['enc3_gradients'][0])
            np.testing.assert_allclose(channels.C, archived['enc3_C'][0], atol=1e-14, rtol=0)
            row = frame[frame.filename.eq(sample['filename'])].iloc[0]
            if not np.isclose(summary['mean_C_recomputed'], row.mean_C_active, atol=1e-14, rtol=0):
                raise ValueError('C differs from original diagnostics.')
            errors = {}
            for method in ('gradcam', 'hirescam'):
                raw = archived[f'enc3_{method}_raw'][0]
                np.testing.assert_allclose(reconstructed[method], raw, atol=1e-6, rtol=1e-5)
                errors[f'{method}_raw_max_reconstruction_error'] = float(np.abs(reconstructed[method] - raw).max())
        folder = output / 'activations'
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder / f'{Path(sample["filename"]).stem}.npz', enc3_activations=activation)
        channels.insert(0, 'filename', sample['filename'])
        all_channels.append(channels)
        contributions.append({'filename': sample['filename'], **summary})
        activation_checks.append({'filename': sample['filename'], 'logits_identical': True, **errors})
        print(f'Activation/archived-map verification {index}/45: {sample["filename"]}', flush=True)
    if initial_state != state_fingerprint(model):
        raise ValueError('Forward passes changed model state.')
    channel_frame = pd.concat(all_channels, ignore_index=True)
    frame = frame.merge(pd.DataFrame(contributions), on='filename', validate='one_to_one')
    frame.to_csv(output / 'per_image.csv', index=False)
    channel_frame.to_csv(output / 'per_channel.csv', index=False)
    pd.DataFrame(activation_checks).to_csv(output / 'activation_checks.csv', index=False)
    adverse = frame[frame.high_C_image & frame.dice_delta.lt(-1e-12)].sort_values('mean_C_active', ascending=False)
    adverse.to_csv(output / 'high_compensation_adverse_cases.csv', index=False)
    print('Computing whole-group bootstrap correlations...', flush=True)
    records, draws = cluster_correlations(frame.mean_C_active, frame.dice_delta, frame.similarity_group)
    for r in records:
        r['analysis'] = 'image_level_cluster_bootstrap'
    grouped = frame.groupby('similarity_group').agg(C=('mean_C_active', 'mean'), delta=('dice_delta', 'mean'),
                                                   n=('filename', 'size')).reset_index()
    group_records, group_draws = cluster_correlations(grouped.C, grouped.delta, grouped.similarity_group)
    for r in group_records:
        r['analysis'] = 'equal_weight_group_means'
    correlations = pd.DataFrame(records + group_records)
    correlations.to_csv(output / 'correlations.csv', index=False)
    grouped.to_csv(output / 'group_means.csv', index=False)
    np.savez_compressed(output / 'bootstrap_draws.npz', image_level=draws, group_means=group_draws)
    class_records = []
    for label, group in frame.groupby('label'):
        class_records.append({'label': label, 'n_images': len(group), 'n_groups': group.similarity_group.nunique(),
                              'pearson': correlation(group.mean_C_active, group.dice_delta),
                              'spearman': correlation(group.mean_C_active, group.dice_delta, True)})
    pd.DataFrame(class_records).to_csv(output / 'descriptive_by_class.csv', index=False)
    jackknife = []
    for identifier, group in frame.groupby('similarity_group'):
        kept = frame[frame.similarity_group.ne(identifier)]
        jackknife.append({'excluded_group': identifier, 'excluded_images': len(group),
                          'pearson': correlation(kept.mean_C_active, kept.dice_delta),
                          'spearman': correlation(kept.mean_C_active, kept.dice_delta, True)})
    pd.DataFrame(jackknife).to_csv(output / 'leave_one_group_out.csv', index=False)
    make_figures(output, frame, correlations, channel_frame)
    if inventory(source) != original_inventory:
        raise ValueError('Previous results changed during follow-up.')
    checks = {'previous_report_files_unchanged': True, 'model_state_unchanged': True,
              'all_45_logits_match_archives': True, 'all_90_raw_maps_reconstructed': True,
              'model_state_sha256': initial_state,
              'max_reconstruction_error': max(max(v for k, v in row.items() if k.endswith('_error')) for row in activation_checks)}
    write_json(output / 'checks.json', checks)
    write_report(output, frame, correlations, pd.DataFrame(class_records), pd.DataFrame(jackknife), adverse, checks)
    print(correlations.to_string(index=False), flush=True)


def write_report(output, frame, correlations, by_class, jackknife, adverse, checks):
    fields = ['filename', 'label', 'similarity_group', 'mean_C_active', 'dice_gradcam', 'dice_hirescam', 'dice_delta',
              'high_C_channel_fraction', 'high_C_hirescam_energy_share']
    channel_summary = frame[['high_C_channel_fraction', 'high_C_hirescam_energy_share', 'high_C_gradcam_energy_share',
                             'high_C_difference_energy_share', 'C_weighted_by_hirescam_energy',
                             'hirescam_positive_map_relative_change_without_high_C',
                             'C_vs_hirescam_energy_spearman']].agg(['mean', 'median', 'min', 'max']).T.reset_index(names='diagnostic')
    channel_summary.to_csv(output / 'channel_summary.csv', index=False)
    paragraphs = [
        '# Research Gap 1 — compensation des gradients et localisation XAI',
        'Rapport complémentaire exploratoire : mêmes 45 IRM, mêmes classes cibles et couche enc3, '
        'mêmes Dice archivés au seuil principal 0,4. Aucun réentraînement ni recalcul des scores de localisation. '
        'Tous les fichiers du rapport précédent ont été contrôlés par SHA256 avant/après et conservés.',
        '## Relation par image et dépendance pHash',
        'C est la moyenne arithmétique des C_k des canaux actifs, recalculée depuis les gradients archivés '
        'et vérifiée contre les valeurs enregistrées. Delta Dice = HiResCAM − Grad-CAM.',
        'Les 45 images appartiennent à 33 groupes pHash : 29 singletons, 3 groupes de 2 et un groupe de 10. '
        'Un groupe traverse plusieurs classes. Les coefficients sur 45 images sont descriptifs ; leurs '
        'IC à 95 % utilisent 20 000 rééchantillonnages de groupes entiers avec remise (seed 42). '
        'Chaque groupe tiré conserve toutes ses images ; un groupe tiré deux fois est présent deux fois. '
        'Les rangs moyens de Spearman sont recalculés à chaque tirage. Pas de p-values fondées sur '
        '45 observations indépendantes. Les IC sont des percentiles, sous hypothèse d’indépendance entre groupes.',
        markdown_table(correlations),
        'La sensibilité equal_weight_group_means donne le même poids aux 33 moyennes de groupe ; '
        'elle décrit une autre pondération et ne remplace pas le coefficient par image. '
        'n_observations désigne 45 images pour la première analyse et 33 moyennes de groupe pour la seconde ; '
        'les deux utilisent les mêmes 45 images sources. La composition en classes peut varier entre '
        'tirages du bootstrap global, puisqu’un groupe traverse plusieurs classes. '
        'Les groupes pHash ne sont pas des patients vérifiés. Avec seulement 33 groupes et un grand groupe, '
        'les intervalles restent exploratoires. Un IC contenant zéro ne démontre ni association monotone '
        'positive robuste, ni absence de toute relation.',
        '## Sensibilité aux classes et aux groupes', markdown_table(by_class),
        'Les corrélations par classe sont descriptives, sans test supplémentaire ni ajustement causal. '
        'Les classes peuvent expliquer une partie de la relation globale ; ne pas interpréter la corrélation '
        'poolée comme une preuve de mécanisme.',
        f'En retirant successivement chacun des 33 groupes : Pearson varie de {jackknife.pearson.min():.4f} '
        f'à {jackknife.pearson.max():.4f}, Spearman de {jackknife.spearman.min():.4f} à {jackknife.spearman.max():.4f}. '
        'Détails dans leave_one_group_out.csv.',
        '## Compensation forte et résultat défavorable',
        f'Pour décrire ces cas, compensation forte signifie C au moins égal au troisième quartile '
        f'({frame.C_high_image_cutoff.iloc[0]:.6f}) : {int(frame.high_C_image.sum())} images. '
        f'Parmi elles, {len(adverse)} ont un Delta Dice négatif. Cette définition est postérieure à '
        'l’étude initiale, descriptive et non choisie pour maximiser une différence de Dice ; elle ne '
        'modifie aucun seuil CAM ni la sélection des 45 images.', markdown_table(adverse[fields]),
        '## Compensation et contribution des canaux',
        'Les activations manquaient dans les archives : une passe avant seule, sans backward, a permis '
        'de récupérer A sur les mêmes entrées et avec les mêmes poids. Les logits sont identiques '
        'aux archives pour les 45 images. Les gradients archivés sont réutilisés. '
        'La somme des termes ci-dessous reproduit les deux cartes brutes archivées pour chaque image ; '
        f'écart maximal observé : {checks["max_reconstruction_error"]:.3g}.',
        'Pour HiResCAM : T_k=A_k*G_k. Pour Grad-CAM : T_k=A_k*mean_spatial(G_k). '
        'Pour leur différence : T_k_diff=T_k_HiRes−T_k_Grad. '
        'L’importance algébrique est E_k=sum_spatial(|T_k|). '
        'La part d’énergie des canaux fortement compensés (C_k≥0,8, règle fixée avant cette analyse) '
        'est sum_high(E_k)/sum_all(E_k). La moyenne de C pondérée par E_HiRes permet de comparer '
        'le diagnostic non pondéré à une mesure tenant compte des activations.', markdown_table(channel_summary),
        'Les parts sont des parts de magnitude des termes AVANT sommation entre canaux et ReLU. '
        'Elles ne sont pas des pourcentages de la carte finale, des contributions causales ou des '
        'fractions de pixels tumoraux : les termes peuvent se compenser entre canaux. '
        'Un C élevé est invariant à l’échelle du gradient et peut correspondre à des termes très faibles '
        'si les activations sont faibles.',
        'Le diagnostic positive_map_relative_change_without_high_C compare ReLU(sum_all T) à '
        'ReLU(sum_low T), à résolution native 16×16, par une distance L1 divisée par la masse positive '
        'de la carte complète. Il s’agit uniquement d’un retrait algébrique de termes, sans nouvelle '
        'inférence, renormalisation, modification du modèle ou remplacement des cartes évaluées. '
        'Ce ratio peut dépasser 1. Les 11 520 canaux ne sont pas traités comme autant d’observations '
        'indépendantes ; la corrélation C_k/énergie est résumée séparément pour chaque image.',
        '## Portée',
        'Compensation, magnitude des termes et gain de Dice sont trois quantités distinctes. '
        'Cette analyse ne suppose ni qu’un C plus élevé améliore la localisation, ni qu’une carte '
        'plus proche du masque est plus fidèle au classifieur. Les scores concernent les cartes de '
        'classification XAI ; la branche de segmentation n’est pas évaluée. Aucun seuil n’a été '
        'optimisé à partir de ces corrélations.',
        '## Références et reproduction',
        '- [Pearson — SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.pearsonr.html)\n'
        '- [Spearman — SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html)\n'
        '- [Bootstrap par groupes — Stata](https://www.stata.com/support/faqs/statistics/bootstrap-with-panel-data/)\n'
        '- [Grad-CAM — implémentation](https://github.com/jacobgil/pytorch-grad-cam/blob/master/pytorch_grad_cam/grad_cam.py)\n'
        '- [HiResCAM — implémentation](https://github.com/jacobgil/pytorch-grad-cam/blob/master/pytorch_grad_cam/hirescam.py)',
        '```powershell\n.\\.venv\\Scripts\\python.exe -m brisc_mri.xai.analyze_compensation '
        '--output reports/xai_gap1_compensation_reproduction\n```',
    ]
    (output / 'report.md').write_text('\n\n'.join(paragraphs) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
