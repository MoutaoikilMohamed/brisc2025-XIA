# Lancer le projet partage sur GitHub

Depot du groupe : <https://github.com/MoutaoikilMohamed/brisc2025-XIA>.
Ce travail reutilise le [projet BRISC2025 d'origine](https://github.com/Wilayat-1472/brisc2025-trustworthy-multitask-mri)
et ses poids entraines. Aucun reentrainement du CNN n'est necessaire.

## 1. Recuperer le code et installer l'environnement

Installer Python 3.11 et Git, puis ouvrir PowerShell :

```powershell
git clone https://github.com/MoutaoikilMohamed/brisc2025-XIA.git
cd brisc2025-XIA
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[dev,xai]"
```

Chacun cree son propre `.venv`. Ne pas copier l'environnement d'un autre PC.
Les commandes utilisent directement le Python du venv, sans activation.
Le pipeline XAI fonctionne sur CPU. L'installation complete inclut aussi les
dependances de l'interface existante ; aucune interface nouvelle n'a ete ajoutee.

Les versions utilisees pour les resultats archives sont decrites dans les
protocoles. Pour retrouver la selection fondee sur les groupes de validation,
la version utilisee de scikit-learn est 1.9.0 :

```powershell
.\.venv\Scripts\python.exe -m pip install scikit-learn==1.9.0 numpy==2.4.6 pandas==2.3.1 scipy==1.16.3 Pillow==12.1.0
```

## 2. Ajouter le dataset et verifier les poids

Recuperer [BRISC2025](https://www.kaggle.com/datasets/briscdataset/brisc2025)
separement et decompresser le dossier pour obtenir :

```text
brisc2025-XIA/
  brisc2025/
    classification_task/
      train/
      test/
    segmentation_task/
      train/
      test/
  data/brisc2025_clean.csv
  models/brisc2025_bundle.joblib
```

Le dataset n'est pas versionne. Le manifeste de separation stricte est inclus.
Les poids sont telecharges separement depuis un commit fige du depot d'origine :

```powershell
Invoke-WebRequest -UseBasicParsing -Uri 'https://raw.githubusercontent.com/Wilayat-1472/brisc2025-trustworthy-multitask-mri/df37ad87665c5ee50f0fe30ea0f0a4f4a9cab27b/models/brisc2025_bundle.joblib' -OutFile 'models/brisc2025_bundle.joblib'
$modelChecksum = (Get-FileHash 'models/brisc2025_bundle.joblib' -Algorithm SHA256).Hash.ToLower()
if ($modelChecksum -ne '4260aca0d2f371c54c681328469a9a8e3a768439e622c677f9cd02b5b55ed4bd') { throw 'Model checksum mismatch' }
```

Si vous avez deja les poids, verifier leur empreinte plutot que les telecharger
a nouveau. Le fichier fait 91 740 529 octets ; [details](../models/README.md).
Les poids conservent leur provenance d'origine ; ils ne resultent pas d'un nouvel
entrainement par notre groupe.

## 3. Lancer les deux etapes du pipeline

Depuis la racine du depot :

```powershell
.\.venv\Scripts\python.exe -m brisc_mri.xai.evaluate --stage all --output reports/comparaison_camarades
.\.venv\Scripts\python.exe -m brisc_mri.xai.analyze_compensation --source reports/comparaison_camarades --output reports/compensation_camarades
```

La premiere commande selectionne 45 images de validation et 45 du test strict,
15 par classe tumorale pour chacun des deux sous-ensembles. Elle verrouille le
seuil principal sur la validation avant d'evaluer le test. Les quatre seuils
predefinis sont conserves dans les tableaux.

La seconde reutilise les resultats de la premiere. Elle ne change ni la selection
ni les scores, et verifie que les resultats sources sont conserves. Elle recupere
les activations par une passe avant seule et utilise les gradients archives.
Elle exige que le seuil principal de l'experience source soit 0,4, comme dans
l'experience du groupe ; elle refuse de le remplacer automatiquement.

Changer les noms des dossiers de sortie pour relancer : les resultats existants
ne sont pas ecrases. Ne pas utiliser directement un ancien dossier `reports/`
copie d'un autre ordinateur : ses chemins absolus et son environnement sont
lies a l'ordinateur ou l'experience a ete executee. Recreer une experience locale.

Rapports crees :

```text
reports/comparaison_camarades/report.md
reports/compensation_camarades/report.md
```

Les [copies des resultats deja mesures](../results/README.md) sont consultables
sur GitHub, sans lancer le programme. Elles ne contiennent pas toutes les
archives intermediaires necessaires au script d'analyse : utiliser un dossier
produit par la premiere commande comme `--source`.

## 4. Verifier le code et partager ses changements

```powershell
.\.venv\Scripts\python.exe -m pytest -q
git status --short
git diff --check
git add README.md docs brisc_mri tests .github
git diff --cached --stat
git commit -m "Describe the changes"
git push origin main
```

Pour une contribution en parallele, creer une branche et ouvrir une pull request.
Ne jamais ajouter le dataset, `.venv`, des identifiants ou des jetons GitHub.
Les commandes ci-dessus concernent une copie clonee ; le dossier de travail initial
provenait d'une archive ZIP et a ete initialise pour la publication.
