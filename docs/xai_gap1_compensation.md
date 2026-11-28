# Research Gap 1 : compensation et localisation

Ce complément réutilise les 45 images et les résultats de
`reports/xai_quantitative_45/`, sans modifier ce dossier, la sélection, les
classes cibles, les cartes ou le seuil principal **0,4**.

```powershell
.\.venv\Scripts\python.exe -m brisc_mri.xai.analyze_compensation --output reports/xai_gap1_compensation_reproduction
```

Utiliser un nouveau dossier vide. La commande vérifie les empreintes du modèle,
du code initial et du verrou de validation. Les fichiers du rapport précédent
sont inventoriés par SHA256 avant/après. Elle ne choisit aucun nouveau seuil.
Elle utilise SciPy, déjà présent avec `grad-cam` dans l'environnement du prototype.

## Analyse statistique

C par image est la moyenne des C_k actifs, vérifiée depuis les gradients signés
archivés. Delta Dice = HiResCAM − Grad-CAM. Les coefficients de Pearson et
Spearman sont calculés sur les 45 images ; leurs IC percentiles à 95 % utilisent
20 000 rééchantillonnages **de groupes pHash entiers**, avec remise, seed 42.
Les rangs moyens de Spearman sont recalculés après chaque tirage. Aucune p-value
supposant des images indépendantes n'est utilisée.

Les 45 images représentent 33 groupes : 29 singletons, 3 paires et un groupe de
10 images traversant les trois classes. Le bootstrap global conserve chaque
groupe tiré, mais pas forcément les effectifs par classe. Il suppose les groupes
indépendants. Les groupes pHash ne sont pas des identités patient vérifiées.

La sensibilité donne le même poids aux 33 moyennes de groupe. Une autre analyse
retire successivement chaque groupe. Les coefficients par classe sont seulement
descriptifs. Aucun résultat n'est utilisé pour sélectionner un autre seuil.

Résultats effectivement obtenus :

| Analyse | Pearson [IC 95 %] | Spearman [IC 95 %] |
| --- | --- | --- |
| 45 images, bootstrap de groupes | −0,2378 [−0,5024 ; −0,0128] | −0,4017 [−0,6447 ; −0,1254] |
| 33 moyennes de groupe, poids égaux | −0,2594 [−0,5737 ; 0,0197] | −0,4271 [−0,6670 ; −0,0981] |

Ces associations sont exploratoires. Elles ne constituent pas une preuve
causale ; la direction varie selon la classe (positive pour pituitaire,
négative pour gliome et méningiome). Le quart supérieur de C, défini de manière
descriptive sans optimiser sur Dice, commence à 0,617765 : 6 de ses 12 images
ont un Delta Dice négatif.

## Contribution des canaux

Les archives ne contenaient pas les activations. Le script récupère A par une
passe avant seule, sans backward et sans réexécuter les algorithmes CAM.
Les logits correspondent exactement aux archives. Avec les gradients archivés,
la somme des termes par canal reproduit exactement les 90 cartes brutes
originales (écart maximal mesuré : 0).

- HiResCAM : T_k = A_k G_k ; Grad-CAM : T_k = A_k moyenne_spatiale(G_k).
- Magnitude : E_k = somme_spatiale |T_k|.
- Forte compensation d'un canal : C_k ≥ 0,8, fixé avant inspection des
  contributions. Ce seuil diagnostique est distinct du seuil CAM 0,4.
- Moyenne sur les images : ces canaux représentent 27,77 % des canaux,
  24,78 % de la magnitude des termes HiResCAM, 5,97 % de celle des termes
  Grad-CAM et 26,33 % de celle de la différence des termes.
- C pondéré par E_HiResCAM : 0,5670 en moyenne, contre C non pondéré 0,6047.

Ces parts décrivent la magnitude avant sommation entre canaux et ReLU ; elles
ne sont pas des fractions de la carte finale ni des contributions causales.
Les termes peuvent se compenser entre canaux. Un retrait algébrique des termes
C_k ≥ 0,8 change la carte positive native avec une distance L1 relative moyenne
de 0,3618. Cela documente leur effet sur la carte, sans modifier les cartes
évaluées ou recalculer Dice. Les canaux ne sont jamais traités comme 11 520
observations indépendantes.

## Fichiers du rapport complémentaire

Dans `reports/xai_gap1_compensation/` :

- `report.md` : rapport complet en français ; `analysis_protocol.json` : règles,
  versions et provenance ; `checks.json` : contrôles de conservation.
- `per_image.csv` : C, Delta Dice, groupes et contributions pour les 45 images.
- `per_channel.csv` : 11 520 lignes avec P_k, N_k, C_k et magnitudes des termes.
- `correlations.csv`, `group_means.csv`, `bootstrap_draws.npz`,
  `descriptive_by_class.csv`, `leave_one_group_out.csv` : analyses statistiques.
- `high_compensation_adverse_cases.csv` : les six contre-exemples.
- `compensation_vs_dice.png` / `.svg` : dispersion exportable ;
  `channel_contributions.png` : compensation et magnitude des termes.
- `activations/` : activations récupérées, dans le nouveau rapport uniquement ;
  `activation_checks.csv` : vérification des logits et cartes brutes.

## Vérifications logicielles

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
.\.venv\Scripts\python.exe -m pytest -q tests/test_xai_compensation_analysis.py
```

Quatre tests vérifient les coefficients contre SciPy (avec ex æquo), le tirage
de groupes complets et leur multiplicité, la reproductibilité et les tirages
dégénérés, ainsi que le cas d'un canal parfaitement compensé à activation nulle
qui ne contribue donc pas à la carte.

Références : [SciPy Pearson](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.pearsonr.html),
[SciPy Spearman](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html),
[bootstrap de groupes](https://www.stata.com/support/faqs/statistics/bootstrap-with-panel-data/),
[implémentations CAM](https://github.com/jacobgil/pytorch-grad-cam).
