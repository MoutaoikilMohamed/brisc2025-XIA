# Résultats mesurés de l'étude XAI

Ces fichiers sont des copies de synthèse des expériences locales, sans
réentraînement. Ils permettent de consulter les résultats depuis GitHub.
Les archives originales dans `reports/` sont conservées localement sans modification.

- [Comparaison sur 45 IRM](xai_quantitative_45/report.md) : 15 gliomes,
  15 méningiomes et 15 tumeurs pituitaires du test strict. La validation utilise
  45 autres images et fixe le seuil principal commun à 0,4.
- [Compensation des gradients](xai_gap1_compensation/report.md) : mêmes 45 IRM,
  mêmes Dice et seuil ; 33 groupes pHash pour les intervalles par bootstrap.

Les CSV, tableaux, graphiques et cas défavorables sont publiés. Les rapports
décrivent également des fichiers intermédiaires lourds qui ne font pas partie
de cette copie : gradients complets, activations, CAM par image et tirages du
bootstrap. Les masques et IRM bruts restent dans le dataset séparé. Les figures
de cas défavorables contiennent les exemples du dataset utilisés dans l'étude.

Pour reproduire les archives complètes, suivre [les commandes](../docs/github.md).
Les dossiers `results/` sont des résultats consultables, pas un dossier `--source`
complet pour le script d'analyse de compensation.

À 0,4, Dice moyen : Grad-CAM 0,1538 ; HiResCAM 0,2255. HiResCAM perd sur
14 des 45 images et n'a pas l'avantage moyen aux seuils 0,6 et 0,8.
Ces métriques évaluent la localisation des cartes de classification XAI,
pas la branche de segmentation ou une amélioration générale de fidélité.
Une forte compensation ne garantit pas un gain de Dice.

La provenance et les empreintes des fichiers copiés figurent dans
`publication_manifest.json`. Aucune ancienne adresse absolue d'ordinateur n'est
nécessaire pour lancer les nouvelles expériences.
