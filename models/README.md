# Poids BRISC2025 existants

Le pipeline utilise `models/brisc2025_bundle.joblib`, sans reentrainement.
Le binaire reste local et n'est pas duplique dans ce depot. Le transfert Git
contenant les poids a expire (HTTP 408) ; le depot d'origine heberge exactement
le meme fichier. Son identifiant d'objet Git a ete compare au fichier local.

Depuis la racine du depot, dans PowerShell :

```powershell
Invoke-WebRequest -UseBasicParsing -Uri 'https://raw.githubusercontent.com/Wilayat-1472/brisc2025-trustworthy-multitask-mri/df37ad87665c5ee50f0fe30ea0f0a4f4a9cab27b/models/brisc2025_bundle.joblib' -OutFile 'models/brisc2025_bundle.joblib'
$modelChecksum = (Get-FileHash 'models/brisc2025_bundle.joblib' -Algorithm SHA256).Hash.ToLower()
if ($modelChecksum -ne '4260aca0d2f371c54c681328469a9a8e3a768439e622c677f9cd02b5b55ed4bd') { throw 'Model checksum mismatch' }
```

Si le fichier est deja present, verifier son empreinte sans le remplacer.

- Taille : **91 740 529 octets**.
- SHA256 : `4260aca0d2f371c54c681328469a9a8e3a768439e622c677f9cd02b5b55ed4bd`.
- Objet Git : `d093fac315470b23298266693a202ac5c942d8aa`.
- Commit source fige : `df37ad87665c5ee50f0fe30ea0f0a4f4a9cab27b`.
- [Depot d'origine](https://github.com/Wilayat-1472/brisc2025-trustworthy-multitask-mri).

Le bundle conserve les classes, plans, normalisation, poids et metadonnees de
calibration d'origine. Il ne constitue pas une nouvelle contribution du groupe.
Les conditions applicables aux poids et au dataset restent celles de leur source.
