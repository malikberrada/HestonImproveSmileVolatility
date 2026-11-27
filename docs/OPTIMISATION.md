# Optimisation du skew court et de l’identification du noyau

`EtenduSkewReduit` est une variante du moteur Heston-regime en Python 3.12 x64. Sur les six strikes TXO réservés à un jour du 24 novembre 2026, l’erreur absolue de pente passe de 0,838 à 0,141. Sur les 42 options de test de cette séance, la RMSE de prix passe de 78,51 à 78,66 points. Les références, le code source, la roue Python du moteur et les deux captures utilisées sont inclus.

## Recalcul sous Windows

Depuis le dossier extrait qui contient `Lancer.py`, exécuter les deux commandes suivantes dans PowerShell. La première réutilise le calibrage `reference/market` fourni dans l’archive, reconstruit le panel à partir du snapshot et **réestime** le noyau réduit et la surface. La deuxième recalcule les RMSE et les pentes à partir des prix par contrat et les compare aux témoins. Le lanceur installe les dépendances par roues pip. Le calcul GPU utilise CuPy et NVRTC sur un pilote compatible CUDA 13.0. [Installation de CuPy](https://docs.cupy.dev/en/stable/install.html)

```powershell
py -3.12 .\Lancer.py optimise --backend cuda --arch 86 --threads 10 --snapshot .\data\20261124.csv.gz --out .\runs\skew_id
py -3.12 .\Verifier_optimisation.py .\runs\skew_id
```

Pour réutiliser un calibrage personnel, ajouter `--base "F:\chemin\vers\quatre_echeances"` à la première commande. Ce dossier doit contenir les résultats de `run --objective market`, les paramètres du noyau régularisé, l’audit des entrées et la sélection par échéance. Les empreintes des entrées et la séance sont vérifiées. Chaque exécution utilise un nouveau dossier de sortie.

Pour refaire **également le calibrage initial et la sélection des variantes** à partir des cotations brutes, utiliser la commande suivante. Le contrôle `table` porte sur les anciens modèles du 24 novembre. Le vérificateur ci-dessous contrôle le nouveau.

```powershell
py -3.12 .\Lancer.py run --backend cuda --arch 86 --threads 10 --objective market --skew-id --compare-reference table --snapshot .\data\20261124.csv.gz --out .\runs\skew_id_complet
py -3.12 .\Verifier_optimisation.py .\runs\skew_id_complet
```

Les deux autres contrôles emploient les mêmes règles d’estimation.

```powershell
py -3.12 .\Lancer.py optimise --backend cuda --arch 86 --snapshot .\data\20241115.csv.gz --base .\reference\market --out .\runs\skew_id_2024
py -3.12 .\Lancer.py optimise --backend cuda --arch 86 --snapshot .\data\20261124.csv.gz --base .\reference\night --out .\runs\skew_id_nuit
```

Pour valoriser d’autres options de la date du calibrage, utiliser les conventions du CSV d’exemple.

```powershell
py -3.12 .\Lancer.py price --backend cuda --arch 86 --fit .\runs\skew_id\results.json --model EtenduSkewReduit --contracts .\examples\contrats.csv --out .\runs\prix_skew_id
```

Le mode CPU s’obtient en remplaçant `--backend cuda --arch 86` par `--backend cpu`. Il utilise NumPy. Les contrôles fournis ici ont été exécutés sous Linux sur CPU.

## Résultats sur les strikes réservés

Le skew est la pente d’une régression de la volatilité implicite sur le log-strike forward, dans la fenêtre $|\log(K/F)|\leq 0{,}025$. Une unité de pente correspond à une variation d’environ un point de volatilité pour 1 % de log-strike. Les cotations de test ont été réservées par strike avant la construction des forwards. Les deux dates avaient déjà été étudiées lors du développement du projet.

| Séance et maturité | Strikes ATM de test | Marché | Heston | EtenduEcheances | EtenduSkewReduit | Baisse de l’erreur absolue de pente face à EtenduEcheances |
|---|---:|---:|---:|---:|---:|---:|
| 24 novembre 2026, environ 1 jour | 6 | −0,647 | −0,082 | −1,484 | −0,505 | 83,14 % |
| 15 novembre 2024, environ 5 jours | 11 | −1,562 | −1,297 | −1,432 | −1,540 | 83,00 % |

Sur les 31 strikes proches de la monnaie du 25 novembre, apprentissage et test réunis, la pente de marché vaut −0,384, celle de l’ancien modèle −1,578 et celle du nouveau −0,504. Pour le 27 novembre, seuls quatre strikes proches de la monnaie sont disponibles à l’apprentissage. La correction de pente y est désactivée. Le test nocturne comporte un seul strike proche de la monnaie à la première échéance. Une pente nocturne indépendante sur les strikes réservés reste donc indéterminée.

| Séance | Options de test | Heston | EtenduEcheances | EtenduSkewReduit | Prix dans le bid-ask, ancien → nouveau |
|---|---:|---:|---:|---:|---:|
| 24 novembre 2026, régulière | 42 | 114,29 | 78,51 | 78,66 | 32 → 25 |
| 15 novembre 2024, régulière | 40 | 35,16 | 26,17 | 26,56 | 21 → 17 |
| 24 novembre 2026, nocturne | 24 | 15,49 | 9,26 | 18,65 | 19 → 10 |

Sur la séance régulière du 24 novembre, les RMSE du modèle réduit sont de 18,52, 30,24, 74,79 et 199,99 points, dans l’ordre des échéances. Il conserve quatre victoires sur quatre face à Heston. La sélection antérieure utilisait la famille à horloges en séance nocturne. La nouvelle variante ajuste une grille marginale sur un noyau réduit pour les trois séances. Le contrôle nocturne montre le coût de ce choix sur les prix.

## Estimation des paramètres

1. On part du noyau `EtenduReg` déjà estimé sur l’apprentissage. Pour chaque paramètre normalisé sur son domaine, on calcule la dérivée du prix de chacune des options d’apprentissage. Chaque ligne du jacobien est divisée par l’échelle de prix `scale` de l’option, puis par la racine du nombre d’observations. Cette échelle est le maximum du demi-spread, du tick et de 0,0001 fois le forward.
2. On teste l’extinction des petits sauts en fixant `C=0`. Si l’écart maximal sur les prix d’apprentissage reste inférieur ou égal à 0,10 échelle de prix, on retire `C` et on fixe l’exposant devenu inactif `Y=1,5`. Ce choix donne une représentation parcimonieuse compatible avec cette tolérance.
3. Une factorisation QR avec pivot choisit des coordonnées nommées. Le plus faible des coefficients singuliers retenus doit dépasser ou égaler le maximum de 1 et de 0,0001 fois la première valeur singulière du bloc évalué. Le seuil 1 correspond à une échelle de prix en moyenne quadratique pour un déplacement unitaire dans les coordonnées normalisées, selon la linéarisation. Les coordonnées écartées prennent les valeurs de référence du modèle. Les autres sont réestimées avec les pénalités choisies antérieurement sur les plis d’apprentissage. Le rang est recalculé au nouveau point. Le pilote et les pénalités interviennent dans le calibrage. Le calcul du rang utilise uniquement les prix des cotations d’apprentissage.
4. Les vitesses de retour retenues font l’objet d’un profil sur grille avec réoptimisation des autres coordonnées libres sur les seuls prix. Huit scénarios déplacent les milieux des carnets à l’intérieur des fourchettes et réestiment les noyaux complet et réduit, avec pilote et règles de sélection figés. Les plages profilées sont des témoins numériques conditionnels.

Le 24 novembre 2026, le noyau complet a un rang numérique de **12/14** au seuil relatif historique et un rang de **7/14** au seuil d’une échelle de prix. Le calibrage réduit conserve **6/6** à ce second seuil. Les coordonnées ajustées sont `v_s`, `xi_s`, `rho_s`, `v_f`, `kappa_f` et `ell`. La vitesse lente est fixée à 1,4 par an. La vitesse rapide termine à la borne supérieure de 120 par an. Des témoins à 104,80, 112,14 et 120 restent dans les 5 % du meilleur coût de profil exploré.

Le prix final combine 35 % de prix affine et 65 % de prix de grille. Pour mesurer la confusion entre grille et paramètres, on projette le jacobien des prix hybrides hors de l’espace des sensibilités aux nœuds intérieurs de la grille. Au seuil d’une échelle de prix, le rang hybride est **5/6 à grille figée**. Il vaut **0/6 dans le diagnostic conservateur où la grille peut compenser librement**, en relâchant ses contraintes de forme et ses pénalités. Ces valeurs distinguent la stabilité du noyau sous les conventions choisies et l’information que la surface de vanilles apporte sur ses paramètres économiques. Une identification unique des paramètres du modèle hybride reste à établir.

## Estimation de la pente

Pour chaque échéance d’au plus sept jours, on retient les strikes d’apprentissage à moins de 2,5 % en log-moneyness et dont les volatilités implicites de marché et de référence sont calculables. Il faut huit strikes distincts, dont au moins deux de chaque côté du forward. La pente de marché utilise les milieux bid-ask. Une suppression successive de chaque strike donne une erreur-type jackknife. Si l’écart entre la pente de marché et la pente de la surface réduite initiale vaut $d$ et l’erreur-type vaut $s$, la correction visée vaut $d\,d^2/(d^2+s^2)$.

La correction agit sur les nœuds autour du forward. Un programme quadratique pénalise les changements de valeur et de courbure et vise la pente en volatilité implicite. Il recalcule les vegas et les volatilités implicites après chaque pas. Les contraintes portent sur la positivité de la valeur temps, la convexité en strike et l’ordre calendaire de la branche discrète. La pénalité de la grille initiale et le poids des règlements sont ceux sélectionnés sur les plis d’apprentissage de la famille marginale. Les règlements de strikes réservés sont exclus.

Pour la tranche à un jour, la pente observée sur les 25 strikes d’apprentissage vaut −0,246, avec une erreur-type jackknife de 0,659. Les seules fourchettes d’IV, considérées indépendamment, donnent une enveloppe extérieure de pente de −4,646 à +4,116. La mesure au milieu du carnet est donc sensible à la convention de prix. Les observations portent sur des maturités cotées finies. La limite mathématique de la dérivée à la monnaie quand la maturité tend vers zéro constitue une autre question.

## Vérifications et fichiers

Le contrôle par masquage a retiré bid, ask, volume et règlement de 1 560 lignes brutes de strikes réservés. Il retrouve les mêmes 134 cotations et 164 règlements d’apprentissage, puis les mêmes paramètres, la même grille et les mêmes pentes calibrées sur CPU. Un calcul indépendant a repris 25 prix réservés sur les trois séances par résolution des équations de Riccati, inversion de Fourier et intégration du payoff contre les masses de la grille. L’écart maximal est inférieur à 0,000000001 point.

| Fichier | Contenu |
|---|---|
| `Resultats_optimisation.csv` | Mesures par séance, modèle, échéance et échantillon |
| `Temoins_optimisation.json` | Références numériques lues par le vérificateur |
| `DATE/EtenduSkewReduit_prices.csv` dans le dossier de sortie | Prix, IV, spread, strike et indicatrice de test |
| `DATE/comparaison_skew.json` | RMSE et pentes sur l’apprentissage, le test et le panel complet |
| `DATE/identification_skew.json` | Paramètres libres et fixés, valeurs singulières, profils, rang hybride et huit scénarios de cotations |
| `results.json` | Paramètres et surface à transmettre à la commande `price` |

Le vérificateur demande les mêmes contrats, les mêmes milieux de carnet, les mêmes RMSE de test arrondies au centième, les mêmes paramètres libres et les mêmes rangs. Il accepte jusqu’à 0,01 point d’écart par prix et 0,001 sur les pentes comparées. Les attributions des données figurent dans `data/ATTRIBUTION.md`.

Depuis le dossier extrait, la commande suivante recrée un ZIP autonome contenant le code, la roue pip, les captures et les témoins. Le chemin de destination doit être disponible.

```powershell
py -3.12 .\Generer_archive.py --out ..\HestonImproveSmileVolatility-source.zip
```
