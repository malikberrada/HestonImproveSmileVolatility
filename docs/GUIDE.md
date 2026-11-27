# HestonRegime — options TXO avec CuPy et NumPy

La commande `par-contrat` recalibre les demi-vies près de chaque strike, puis vérifie les prix contre les fourchettes TXO et chiffre leur sensibilité au choix du calibrage. [Résultats des 42 contrats et commandes PowerShell](PAR_CONTRAT.md)

La commande `discriminer` compare deux vitesses rapides sur les mêmes options réservées. Elle publie les prix contrat par contrat et deux certificats vérifiables sur les fourchettes TAIFEX. [Résultats, hypothèses et commandes Windows](DISCRIMINATION.md)

La commande `limites` prolonge le skew jusqu’à maturité nulle et compare les vitesses rapides sur les mêmes cotations. `LIMITES.md` contient la preuve, les résultats TXO, la procédure d’identification par quatre fourchettes de variance et les commandes Windows. [Lancer et vérifier la nouvelle optimisation](LIMITES.md)

La commande `optimise` réestime le noyau réduit et ajuste le skew à très court terme. Les instructions PowerShell, les mesures sur les strikes réservés et les diagnostics des paramètres figurent dans [OPTIMISATION.md](OPTIMISATION.md).

Ce paquet valorise et calibre des vanilles européennes. Le modèle complet combine deux facteurs de variance, des sauts baissiers de deux types et un calendrier d’annonces. `EtenduReg` ajuste la même dynamique et choisit les poids de régularisation sur trois plis internes. Le programme compare chaque variante à Heston et au modèle à deux facteurs seul.

**Sur les quatre échéances de test du 24 novembre 2026, `EtenduEcheances` devance Heston.** La RMSE globale sur les 42 cotations TXO est de 78,51 points pour `EtenduEcheances`, de 79,12 pour la version entièrement affine `EtenduHorloges` et de 114,29 pour Heston. Le modèle précédent `EtenduReg` reste accessible avec sa RMSE de 81,48. La conception de cette révision a utilisé le diagnostic d’un premier essai sur cette même séance. [Résultats, ablations et contrôle nocturne](RESULTATS.md) · [Modèle, calcul numérique et sélection](MODELE.md)

## Exécution sur Windows et RTX 3090

Extraire entièrement le ZIP. Ouvrir PowerShell dans le dossier contenant `Lancer.py`. Il faut Python 3.12 x64, pip et un pilote NVIDIA compatible CUDA 13.0. Le lanceur affiche le chemin et la version du Python qui exécutera pip et le calcul. Il réutilise `.venv` si son interpréteur est CPython 3.12 64 bits avec pip. Sinon, il crée ou réutilise `.venv-heston-py312` dans le dossier du projet. Si ce nom est déjà occupé par un environnement incompatible, il choisit un suffixe numérique. On peut conserver la session PowerShell active. Le lanceur installe la wheel locale du moteur et les dépendances binaires de CuPy 14.2 pour CUDA 13.0.2. Au premier lancement, NVRTC prépare les deux noyaux FP64 pour le GPU détecté. CuPy met ensuite les noyaux en cache. La valeur 86 de l’option `--arch` demande au moins la capacité de calcul 8.6. Le premier lancement utilise Internet pour les dépendances. Les cotations sont fournies. [Installation de CuPy](https://docs.cupy.dev/en/stable/install.html)

```powershell
py -3.12 .\Lancer.py run --backend cuda --arch 86 --objective market --snapshot .\data\20261124.csv.gz --out .\runs\rtx3090
```

Chaque dossier de résultats est nouveau. Sans `--out`, le programme crée automatiquement un dossier horodaté. La commande ci-dessus calibre le panel du 24 novembre 2026. Le résultat `EtenduEcheances` est affiché avec chaque date d’échéance, son effectif, les deux RMSE et le nombre de victoires. Retirer `--snapshot` pour reproduire les deux séances et le transfert de 2024 à 2026. Le critère `market` équilibre les échéances et ajuste les écarts rapportés aux spreads. Pour le modèle complet régularisé, la validation interne choisit les poids des pénalités par la RMSE globale en points. `--objective market --market-regularization legacy` reproduit la version précédente. `--objective points` calibre directement sur les écarts quadratiques en points.

Pour un affichage indépendant, ouvrir un deuxième PowerShell dans le même dossier. La commande `status` utilise uniquement la bibliothèque standard Python et peut attendre la création du premier fichier de suivi.

```powershell
py -3.12 .\run.py status --out .\runs\rtx3090 --follow
```

La barre suit aussi les deux familles de calibrage, les plis internes, les pénalités et les règlements.

Le terminal affiche le total des étapes achevées, la date, le modèle, le départ, le pli interne, le couple de poids des pénalités et la coordonnée profilée selon l’étape en cours. Chaque barre indique le compteur courant, son unité et le temps écoulé. L’ETA est estimée à partir du débit. Pour le solveur, elle vise le plafond d’appels à la fonction objectif. Chaque Jacobienne groupe plusieurs jeux de paramètres supplémentaires. Un arrêt anticipé affiche son motif et le décompte réel. Un signal d’activité est émis toutes les trois secondes pendant les calculs, l’initialisation CUDA ou les attentes réseau.

Le choix `--skip-expiry` reproduit la procédure de la version précédente. Le mode `--objective points` continue de produire les quatre estimations antérieures. Le contrôle nocturne fourni utilise un panel distinct de la même date.

```powershell
py -3.12 .\Lancer.py run --backend cuda --arch 86 --objective market --session night --snapshot .\data\20261124.csv.gz --out .\runs\nuit
```

## Reproduire les chiffres du 24 novembre 2026

La commande suivante reconstruit le panel depuis la capture et les futures, puis valorise les 176 contrats avec les paramètres et les courbes archivés de chacun des huit modèles directs. Le rapport vérifie chaque prix et chaque borne d’enveloppe à 0,0000001 point et recalcule les RMSE à partir des cotations appariées. Le tableau publié porte sur les 42 options réservées.

```powershell
py -3.12 .\Lancer.py replay --backend cuda --arch 86
```

Pour réestimer les paramètres depuis les données, ajouter `--compare-reference table` à la commande `run` de la séance régulière. Le programme compare les sorties après l’optimisation. `table` demande les mêmes RMSE au centième, les baisses publiées et les quatre victoires. `prices` contrôle aussi les huit modèles contrat par contrat et leurs enveloppes. `bytes` exige en plus les mêmes octets pour les huit tables de prix et les mêmes paramètres et courbes. Le choix du niveau et tous les écarts figurent dans `comparaison_reference.json`.

## Contrôles et performance

```powershell
py -3.12 .\Lancer.py doctor --backend cuda --arch 86
py -3.12 .\Lancer.py test --backend cuda --arch 86
py -3.12 .\Lancer.py verify
py -3.12 .\Lancer.py bench --backend cuda --arch 86 --threads 8 --repeat 30
```

La commande `verify` recalcule les RMSE à partir des carnets appariés, vérifie les paramètres du calibrage de référence sur données masquées et vérifie 40 prix par une inversion de Fourier indépendante et une reconstruction des lois discrètes. Le test CUDA compare les deux moteurs sur les mêmes contrats et paramètres. Le benchmark mesure le rapport des temps CPU/GPU sur la machine utilisée. Le moteur NumPy est accessible avec `--backend cpu`. Sous Linux, employer `python3.12 Lancer.py` avec les mêmes arguments.

Les résultats de référence fournis proviennent de la version C++ sous Linux. Le relevé de compilation CUDA joint décrit cette version historique. Avec le moteur CuPy, `doctor` charge les noyaux et `test` les exécute sur des prix comparés à NumPy et à l’inversion indépendante. [Détails des vérifications](../reference/validation_environnement.json)

## Valoriser ses contrats

Le modèle par défaut pour les nouveaux fits est `EtenduEcheances`. `--model EtenduHorloges` sélectionne la dynamique affine à deux horloges. Le fit inclus permet de valoriser deux contrats d’exemple sans refaire le calibrage.

```powershell
py -3.12 .\Lancer.py price --backend cuda --arch 86 --fit .\reference\market\results.json --fit-date 2026-11-24 --model EtenduEcheances --contracts .\examples\contrats.csv
```

Le fichier d’entrée contient `asof,expiry,forward,strike,side` et, en option, `discount,id`. Les horodatages ISO doivent inclure leur décalage UTC. La date de valorisation à Taipei correspond aux états initiaux calibrés. Le fichier `valuation.csv` donne le prix en points, la volatilité implicite et l’exposition événementielle. `--events` permet de tester explicitement un autre calendrier.

## Ajouter une nouvelle séance

```powershell
py -3.12 .\Lancer.py collect --dir .\captures
```

La collecte affiche les octets reçus, vérifie le schéma, conserve la date fournie par TAIFEX et les empreintes SHA-256. Les fichiers corrigés par le fournisseur sont conservés sous un nom distinct. Remplacer la date dans l’exemple suivant par celle affichée. Répéter `--snapshot` pour inclure plusieurs séances. Le moteur trie les dates et teste le transfert depuis la séance précédente de la série fournie.

```powershell
py -3.12 .\Lancer.py run --backend cuda --objective market --snapshot .\captures\20261124.csv.gz
```

Le fichier futures `AAAAMMJJ_futures.csv.gz` de même date est reconnu automatiquement. `--futures` accepte un chemin explicite par snapshot. Vérifier les échéances et annonces des nouvelles dates, puis fournir si nécessaire `--calendar expiries.csv --events events.csv`. Les nouveaux modèles utilisent les règlements optionnels des seuls strikes d’apprentissage couverts. Une série dont le calendrier est absent est signalée dans `data_audit.json`. Les ressources sources sont quotidiennes et leur licence autorise la redistribution avec attribution. [Sources, droits et conventions](../data/ATTRIBUTION.md)

## Fichiers de résultats

| Fichier | Contenu |
|---|---|
| `progress.json` et `progress.log` | État courant atomique et journal horodaté du run |
| `results.json` et `metrics.csv` | Paramètres, métriques train/test, critères, contrôles numériques et poids de régularisation |
| `DATE/data_audit.json` et `DATE/contracts.csv` | Empreintes, exclusions, nombre de paires, forward et partition par contrat |
| `DATE/*_prices.csv` | Prix observés et théoriques, spread, IV, résidus et témoins de sensibilité |
| `DATE/*_identification.json` | Valeurs singulières, bornes atteintes et profils avec réoptimisation |
| `DATE/calibrage_echeances.json` | Paires retenues pour les forwards, erreurs des plis, règlements, surfaces et paramètres des variantes |
| `tests.json` | Tests analytiques, intégration indépendante et cas structurels |

`reference/comparaison_rmse.json` donne la RMSE globale, par échéance et après retrait successif de chaque échéance. `reference/market/selection_figee.json` contient la calibration réalisée après masquage des carnets externes. Les fichiers `reference/market_legacy` conservent les prix de test antérieurs pour le calcul apparié.

Les dossiers `reference/points`, `reference/market` et `reference/night` contiennent le calibrage direct en points, la séance régulière par spreads et le contrôle nocturne. Les valorisations affines utilisent CuPy sur GPU ou NumPy sur CPU. La projection quadratique creuse et la sélection tournent sur CPU. Les paramètres contrôlables comprennent `--threads`, `--starts`, `--max-nfev`, `--order`, `--profile-grid`, `--profile-budget`, `--rate`, `--window-days` et `--jump-share`. La commande `python run.py run --help` décrit leurs valeurs. Pour exécuter les tests de données depuis un environnement installé, utiliser `python -m unittest discover -s tests -v`.
