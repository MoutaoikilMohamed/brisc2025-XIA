# Research Gap 1 — compensation des gradients et localisation XAI

Rapport complémentaire exploratoire : mêmes 45 IRM, mêmes classes cibles et couche enc3, mêmes Dice archivés au seuil principal 0,4. Aucun réentraînement ni recalcul des scores de localisation. Tous les fichiers du rapport précédent ont été contrôlés par SHA256 avant/après et conservés.

## Relation par image et dépendance pHash

C est la moyenne arithmétique des C_k des canaux actifs, recalculée depuis les gradients archivés et vérifiée contre les valeurs enregistrées. Delta Dice = HiResCAM − Grad-CAM.

Les 45 images appartiennent à 33 groupes pHash : 29 singletons, 3 groupes de 2 et un groupe de 10. Un groupe traverse plusieurs classes. Les coefficients sur 45 images sont descriptifs ; leurs IC à 95 % utilisent 20 000 rééchantillonnages de groupes entiers avec remise (seed 42). Chaque groupe tiré conserve toutes ses images ; un groupe tiré deux fois est présent deux fois. Les rangs moyens de Spearman sont recalculés à chaque tirage. Pas de p-values fondées sur 45 observations indépendantes. Les IC sont des percentiles, sous hypothèse d’indépendance entre groupes.

| coefficient | estimate | ci95_low | ci95_high | valid_draws | undefined_draws | n_observations | n_groups | analysis |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pearson | -0.2378 | -0.5024 | -0.0128 | 20000 | 0 | 45 | 33 | image_level_cluster_bootstrap |
| Spearman | -0.4017 | -0.6447 | -0.1254 | 20000 | 0 | 45 | 33 | image_level_cluster_bootstrap |
| Pearson | -0.2594 | -0.5737 | 0.0197 | 20000 | 0 | 33 | 33 | equal_weight_group_means |
| Spearman | -0.4271 | -0.6670 | -0.0981 | 20000 | 0 | 33 | 33 | equal_weight_group_means |

La sensibilité equal_weight_group_means donne le même poids aux 33 moyennes de groupe ; elle décrit une autre pondération et ne remplace pas le coefficient par image. n_observations désigne 45 images pour la première analyse et 33 moyennes de groupe pour la seconde ; les deux utilisent les mêmes 45 images sources. La composition en classes peut varier entre tirages du bootstrap global, puisqu’un groupe traverse plusieurs classes. Les groupes pHash ne sont pas des patients vérifiés. Avec seulement 33 groupes et un grand groupe, les intervalles restent exploratoires. Un IC contenant zéro ne démontre ni association monotone positive robuste, ni absence de toute relation.

## Sensibilité aux classes et aux groupes

| label | n_images | n_groups | pearson | spearman |
| --- | --- | --- | --- | --- |
| glioma | 15 | 9 | -0.4490 | -0.6434 |
| meningioma | 15 | 13 | -0.3499 | -0.4464 |
| pituitary | 15 | 13 | 0.2583 | 0.3467 |

Les corrélations par classe sont descriptives, sans test supplémentaire ni ajustement causal. Les classes peuvent expliquer une partie de la relation globale ; ne pas interpréter la corrélation poolée comme une preuve de mécanisme.

En retirant successivement chacun des 33 groupes : Pearson varie de -0.3041 à -0.1814, Spearman de -0.4573 à -0.3295. Détails dans leave_one_group_out.csv.

## Compensation forte et résultat défavorable

Pour décrire ces cas, compensation forte signifie C au moins égal au troisième quartile (0.617765) : 12 images. Parmi elles, 6 ont un Delta Dice négatif. Cette définition est postérieure à l’étude initiale, descriptive et non choisie pour maximiser une différence de Dice ; elle ne modifie aucun seuil CAM ni la sélection des 45 images.

| filename | label | similarity_group | mean_C_active | dice_gradcam | dice_hirescam | dice_delta | high_C_channel_fraction | high_C_hirescam_energy_share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| brisc2025_train_00069_gl_ax_t1.jpg | glioma | 38 | 0.6564 | 0.0776 | 0.0000 | -0.0776 | 0.3359 | 0.3003 |
| brisc2025_test_00504_me_sa_t1.jpg | meningioma | 103 | 0.6482 | 0.0391 | 0.0000 | -0.0391 | 0.3242 | 0.2910 |
| brisc2025_train_02144_me_sa_t1.jpg | meningioma | 1951 | 0.6455 | 0.0564 | 0.0000 | -0.0564 | 0.3047 | 0.2883 |
| brisc2025_train_00524_gl_co_t1.jpg | glioma | 1110 | 0.6437 | 0.1013 | 0.0000 | -0.1013 | 0.3359 | 0.2599 |
| brisc2025_train_02161_me_sa_t1.jpg | meningioma | 1960 | 0.6394 | 0.4821 | 0.0847 | -0.3974 | 0.3047 | 0.2789 |
| brisc2025_train_00071_gl_ax_t1.jpg | glioma | 38 | 0.6331 | 0.5022 | 0.2985 | -0.2037 | 0.2969 | 0.2675 |

## Compensation et contribution des canaux

Les activations manquaient dans les archives : une passe avant seule, sans backward, a permis de récupérer A sur les mêmes entrées et avec les mêmes poids. Les logits sont identiques aux archives pour les 45 images. Les gradients archivés sont réutilisés. La somme des termes ci-dessous reproduit les deux cartes brutes archivées pour chaque image ; écart maximal observé : 0.

Pour HiResCAM : T_k=A_k*G_k. Pour Grad-CAM : T_k=A_k*mean_spatial(G_k). Pour leur différence : T_k_diff=T_k_HiRes−T_k_Grad. L’importance algébrique est E_k=sum_spatial(|T_k|). La part d’énergie des canaux fortement compensés (C_k≥0,8, règle fixée avant cette analyse) est sum_high(E_k)/sum_all(E_k). La moyenne de C pondérée par E_HiRes permet de comparer le diagnostic non pondéré à une mesure tenant compte des activations.

| diagnostic | mean | median | min | max |
| --- | --- | --- | --- | --- |
| high_C_channel_fraction | 0.2777 | 0.2812 | 0.2148 | 0.3359 |
| high_C_hirescam_energy_share | 0.2478 | 0.2476 | 0.1845 | 0.3114 |
| high_C_gradcam_energy_share | 0.0597 | 0.0586 | 0.0392 | 0.0899 |
| high_C_difference_energy_share | 0.2633 | 0.2633 | 0.1915 | 0.3306 |
| C_weighted_by_hirescam_energy | 0.5670 | 0.5699 | 0.4419 | 0.6290 |
| hirescam_positive_map_relative_change_without_high_C | 0.3618 | 0.3653 | 0.2076 | 0.5320 |
| C_vs_hirescam_energy_spearman | -0.1498 | -0.1554 | -0.2821 | 0.0111 |

Les parts sont des parts de magnitude des termes AVANT sommation entre canaux et ReLU. Elles ne sont pas des pourcentages de la carte finale, des contributions causales ou des fractions de pixels tumoraux : les termes peuvent se compenser entre canaux. Un C élevé est invariant à l’échelle du gradient et peut correspondre à des termes très faibles si les activations sont faibles.

Le diagnostic positive_map_relative_change_without_high_C compare ReLU(sum_all T) à ReLU(sum_low T), à résolution native 16×16, par une distance L1 divisée par la masse positive de la carte complète. Il s’agit uniquement d’un retrait algébrique de termes, sans nouvelle inférence, renormalisation, modification du modèle ou remplacement des cartes évaluées. Ce ratio peut dépasser 1. Les 11 520 canaux ne sont pas traités comme autant d’observations indépendantes ; la corrélation C_k/énergie est résumée séparément pour chaque image.

## Portée

Compensation, magnitude des termes et gain de Dice sont trois quantités distinctes. Cette analyse ne suppose ni qu’un C plus élevé améliore la localisation, ni qu’une carte plus proche du masque est plus fidèle au classifieur. Les scores concernent les cartes de classification XAI ; la branche de segmentation n’est pas évaluée. Aucun seuil n’a été optimisé à partir de ces corrélations.

## Références et reproduction

- [Pearson — SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.pearsonr.html)
- [Spearman — SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html)
- [Bootstrap par groupes — Stata](https://www.stata.com/support/faqs/statistics/bootstrap-with-panel-data/)
- [Grad-CAM — implémentation](https://github.com/jacobgil/pytorch-grad-cam/blob/master/pytorch_grad_cam/grad_cam.py)
- [HiResCAM — implémentation](https://github.com/jacobgil/pytorch-grad-cam/blob/master/pytorch_grad_cam/hirescam.py)

```powershell
.\.venv\Scripts\python.exe -m brisc_mri.xai.analyze_compensation --output reports/xai_gap1_compensation_reproduction
```


## V?rifications finales

Quatre nouveaux tests passent (13,69 s). Les quatre coefficients ont ?t? compar?s directement ? SciPy ; les intervalles ont ?t? v?rifi?s depuis les tirages sauvegard?s. Les 45 lignes par image et 11 520 lignes par canal sont pr?sentes. Le dossier du rapport pr?c?dent est toujours identique ? son inventaire SHA256 initial.
