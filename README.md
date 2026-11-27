# HestonImproveSmileVolatility

Projet de recherche d’Abdelmalik Berrada sur les options européennes de l’indice taïwanais (TXO). Ce dépôt compare Heston classique à des extensions à deux facteurs. Le protocole réserve des strikes au test, calibre les modèles sur les autres observations et compare les prix au milieu des fourchettes de la séance régulière. Le moteur de valorisation utilise NumPy sur CPU ou CuPy sur GPU et s’installe avec pip.

```powershell
git clone https://github.com/malikberrada/HestonImproveSmileVolatility.git
cd HestonImproveSmileVolatility
```

## Télécharger les données historiques

Depuis la racine du projet, avec Python 3.12 x64, télécharger les données dans un nouveau dossier puis vérifier les fichiers reçus. Ces commandes utilisent uniquement la bibliothèque standard de Python.

```powershell
py -3.12 Donnees.py telecharger --source fournisseur --dossier donnees_telechargees
py -3.12 Donnees.py verifier --dossier donnees_telechargees
```

| Séance | Options | Futures | Source de la commande |
|---|---:|---:|---|
| 15 novembre 2024 | 7 388 lignes | 2 118 lignes | Copies datées des deux CSV officiels, conservées par Internet Archive |
| 24 novembre 2026 | 14 270 lignes | 2 194 lignes | Exports historiques datés de TAIFEX, convertis au format du flux original |

Le contrôle porte sur le SHA-256 des octets **décompressés**, la date de chaque ligne et le nombre d’enregistrements. Les deux calendriers utilisés pour le calcul sont copiés depuis `data/` et contrôlés séparément. Pour télécharger une seule séance, ajouter par exemple `--date 2024-11-15`. Les manifestes, les URLs d’origine, les règles de conversion et l’attribution figurent dans [la notice des données](data/ATTRIBUTION.md).

Si le fournisseur est indisponible, cette commande télécharge les mêmes captures depuis le dépôt Git `origin` à la révision courante, y compris depuis un dépôt privé accessible par Git. Dans un ZIP sans historique Git, indiquer `--depot` suivi de l’URL ou du chemin du bundle. Les fichiers de référence présents dans `data/` permettent aussi une vérification hors ligne.

```powershell
py -3.12 Donnees.py telecharger --source depot --dossier donnees_telechargees
```

## Reproduire les résultats

Pour contrôler immédiatement les 82 contrats à partir des prix de référence et des données téléchargées, utiliser la commande suivante. Elle relit les carnets TAIFEX, vérifie les prévisions gelées et les certificats par échéance, puis recalcule les RMSE et les nombres de prix dans la fourchette.

```powershell
py -3.12 Reproduire.py verifier --donnees donnees_telechargees
```

Pour **réestimer les paramètres à partir des données** sur une RTX 3090, utiliser la commande ci-dessous. Le lanceur prépare un environnement Python 3.12, installe les dépendances pip et sélectionne CuPy pour CUDA 13. Le pilote NVIDIA doit prendre en charge CUDA 13. Le calcul sur CPU utilise le même code de calibration et les bibliothèques NumPy et SciPy. Les deux modes fonctionnent sans CMake.

```powershell
py -3.12 Reproduire.py recalibrer --backend cuda --arch 86 --donnees donnees_telechargees --out runs/reproduction_gpu
```

Sous Linux ou macOS, utiliser `python3.12` à la place de `py -3.12`. Sous Linux, les deux commandes suivantes téléchargent les données et recalibrent les modèles sur CPU.

```bash
python3.12 Donnees.py telecharger --source fournisseur --dossier donnees_telechargees
python3.12 Reproduire.py recalibrer --backend cpu --donnees donnees_telechargees --out runs/reproduction_cpu
```

Le recalibrage appelle successivement `Lancer.py run --objective market` sur les deux dates, puis `Lancer.py par-contrat` sur chacune. Il vérifie les résultats et écrit `rmse_par_contrat.csv` dans le dossier de sortie. Choisir un nouveau dossier pour chaque recalibrage ou omettre `--out` pour obtenir un nom horodaté. Pour revérifier un calcul terminé, utiliser `Reproduire.py verifier --calcul runs/reproduction_cpu --donnees donnees_telechargees`. Sans `--donnees`, les deux commandes lisent `data/`.

## Résultats attendus

La RMSE est exprimée en points d’indice. A et B désignent les deux calibrages par contrat, avec des vitesses rapides de 104,8 et 120 par an, soit des demi-vies de 2,414 et 2,108 jours.

| Séance | Contrats réservés | Heston | EtenduEcheances | A | B | Prix dans la fourchette, Heston / B |
|---|---:|---:|---:|---:|---:|---:|
| 15 novembre 2024 | 40 | 35,16 | 26,17 | 26,69 | 26,56 | 18 / 24 |
| 24 novembre 2026 | 42 | 114,29 | 78,51 | 79,66 | 78,49 | 22 / 35 |

Le 24 novembre 2026, B réduit la RMSE globale de 31,32 % et devance Heston sur trois échéances sur quatre. `EtenduEcheances` le devance sur les quatre. Pour A et B, 33 contrats acceptent les deux prix, deux acceptent seulement B et sept n’en acceptent aucun. Les deux séances ont été examinées pendant le développement. Les résultats mesurent la précision sur les strikes réservés de ces séances. [Tableau par échéance](reference/rmse_par_contrat.csv) · [Analyse des demi-vies](docs/PAR_CONTRAT.md)

## Organisation et tests

| Chemin | Contenu |
|---|---|
| [data/](data/) | Quatre captures, manifestes, calendriers et provenance |
| [hr/](hr/) et [moteur_pip/](moteur_pip/) | Calibration, solveurs, code du moteur et wheel pip correspondante |
| [reference/](reference/) | Calibrages de Heston, variantes, tableaux et contrôles numériques |
| [reference_contrats/](reference_contrats/) | Deux recalibrages par contrat de référence sur CPU |
| [reference_gpu/20261124/](reference_gpu/20261124/) | Exécution CuPy sur RTX 3090, prévisions et journal fournis par l’auteur |
| [docs/GUIDE.md](docs/GUIDE.md) | Valorisation individuelle, rejeu, collecte de nouvelles séances et commandes spécialisées |

Depuis un environnement Python 3.12 x64 activé, ces commandes installent les dépendances et testent la valorisation.

```bash
python -m pip install --only-binary=:all: -r requirements.txt
python -m unittest discover -s tests -v
python Verifier_contrats.py reference_gpu/20261124 --recalculer
```

Le workflow [Reproduction TXO](.github/workflows/reproduction.yml) exécute les contrôles sur Linux et Windows. Son déclenchement manuel permet de lancer le recalibrage CPU complet. Pour recréer le ZIP portable de cette version dans un fichier neuf, exécuter `python Generer_archive.py --out ../HestonImproveSmileVolatility-source.zip` depuis un environnement Python. Le manifeste `SHA256SUMS` couvre les fichiers distribués.
