# Ce que les vanilles TXO disent des deux demi-vies

La séance du 24 novembre 2026 fournit 42 options réservées. Les prix bid et ask et les clés de réservation sont ceux de la distribution précédente. Les vitesses rapides comparées sont 104,8 et 120 par an, soit des demi-vies de 2,414 et 2,108 jours. Une option discrimine individuellement dans ce rapport si une seule des deux prévisions tombe entre son bid et son ask, bornes comprises.

## Résultat sur les 42 options

| Comparaison | Les deux dedans | 104,8 seul | 120 seul | Les deux dehors | RMSE 104,8 et 120, en points |
|---|---:|---:|---:|---:|---:|
| Témoins distribués précédemment | 25 | 0 | 0 | 17 | 77,57 et 78,66 |
| Profils réestimés, correction de surface commune | 34 | 0 | 0 | 8 | 78,55 et 79,55 |
| Profils réestimés, prix de quatre paniers préservés | 30 | 0 | 0 | 12 | 82,14 et 82,68 |
| Autres paramètres figés au même niveau pour les deux vitesses | 33 | 0 | 3 | 6 | 81,20 et 77,16 |

Sur les 25 contrats initialement dans les deux carnets, 24 y restent avec la correction commune et un passe dans la catégorie « les deux dehors ». Dix des 17 contrats initialement manqués sont désormais dans le carnet pour les deux prix. Avec la contrainte de paniers, 22 des 25 y restent et trois sortent pour les deux vitesses. Les trois classements exclusifs qui apparaissent dans la dernière ligne dépendent de l’hypothèse que les autres paramètres sont figés.

Un classement collectif devient possible avec la contrainte de paniers. L’écart de score quadratique pondéré, calculé comme la perte à 104,8 moins la perte à 120, appartient à **[0,008046801 ; 0,152412751]** pour tout vecteur de prix respectant les fourchettes et la forme des calls à chaque échéance. Les 42 observations interviennent dans le score. Le score donne plus d’importance aux erreurs grandes par rapport à la fourchette. La RMSE en points et ce score posent donc des questions différentes. Avec une correction commune sans contrainte de paniers, les bornes deviennent **[−0,029926454 ; 0,106248242]**, et les certificats donnent deux vecteurs de prix admissibles qui inversent effectivement le classement.

Cette préférence est conditionnelle aux deux calibrages et aux portefeuilles de vanilles que la correction préserve. Le 15 novembre 2024, avec 40 autres options réservées et un nouveau calibrage, l’intervalle de la variante à paniers contient zéro. Les deux sens de classement y sont possibles. Les deux panels historiques ont déjà servi à des études antérieures de ce projet. La variante à paniers constitue une vérification exploratoire ajoutée après examen de la comparaison principale.

## Exécution et vérification

Le ZIP contient le projet complet, le patch depuis `Heston_Limites_Persistance.zip`, les deux captures brutes, les résultats prêts à vérifier et le tableau des 42 options du 24 novembre. Depuis le dossier extrait, le premier contrôle utilise uniquement la bibliothèque standard de Python.

```powershell
py -3.12 .\Verifier_vanilles.py .\reference_vanilles\20261124
py -3.12 .\Verifier_vanilles.py .\reference_vanilles\20241115
```

Pour recalibrer avec CuPy et le backend CUDA, choisir un répertoire de sortie neuf. Le lanceur utilise pip et Python 3.12 x64. Le mode CPU utilise les mêmes équations avec NumPy.

```powershell
py -3.12 .\Lancer.py discriminer --backend cuda --arch 86 --snapshot .\data\20261124.csv.gz --out .\runs\demi_vies
py -3.12 .\Verifier_vanilles.py .\runs\demi_vies
```

L’option `--repricer` du vérificateur recalcule les quatre modèles et les deux témoins de proximité avec NumPy. Elle s’exécute avec le Python dont le lanceur affiche le chemin. Dans un environnement virtuel dédié nommé `.venv-heston-py312`, la commande est

```powershell
.\.venv-heston-py312\Scripts\python.exe .\Verifier_vanilles.py .\runs\demi_vies --repricer
```

Pour valoriser un fichier de contrats avec le calibrage conditionnel retenu à 120/an, utiliser le nom de modèle suivant. La commande `limites` de la version précédente reste disponible pour le calibrage consacré au skew.

```powershell
py -3.12 .\Lancer.py price --backend cuda --arch 86 --fit .\runs\demi_vies\results.json --model VanillesPaniers_120 --contracts .\examples\limite_courte.csv --out .\runs\prix_paniers
py -3.12 .\Generer_archive.py --out ..\HestonImproveSmileVolatility-source.zip
```


## Apprentissage et sélection

1. Le hash historique réserve le couple série–strike avant d’utiliser les prix. Il s’applique aux deux côtés du marché et aux deux séances. Les 42 contrats du test restent valorisés avec leurs forwards d’origine. L’audit du vérificateur retrouve leurs fourchettes dans le CSV brut et les mêmes contrats dans le manifeste de la version précédente.
2. Le modèle ajuste les carnets de 13 h 45 à Taipei et de la séance antérieure de 5 h. Les niveaux courants de variance lente et rapide sont propres à chaque séance. La volatilité de la variance lente, sa corrélation et l’intensité de saut sont communes. La vitesse lente vaut 1,4/an. Le noyau réduit éteint les petits sauts de Lévy. Les niveaux de long terme et les autres conventions sont les mêmes pour les deux hypothèses.
3. Sur le train, les cotations ITM sont converties par parité quand le forward est documenté par au moins trois paires. Une marge fondée sur la dispersion des forwards de parité de l’apprentissage tient compte de leur imprécision. Les intervalles concordants sont intersectés. En cas de conflit, on garde la cotation OTM directe et on compte le conflit. On retient au plus une observation par séance, série et strike. Au total, le 24 novembre fournit 140 observations de jour, dont six strikes supplémentaires, et 79 de nuit. TAIFEX publie les meilleurs bid et ask de la séance. Les données distribuées ne donnent pas l’horodatage propre à chaque ligne. [Données officielles et attribution](../data/ATTRIBUTION.md)
4. Une première optimisation à la moyenne géométrique des deux vitesses donne les sensibilités du prix à la vitesse et aux paramètres concurrents. Dans chaque séance et échéance, les poids peuvent varier de la moitié au double de leurs valeurs initiales, à masse totale constante. On maximise localement l’information restante après projection sur les sensibilités des autres paramètres. Sur le train final, le critère passe de 0,02305 à 0,04265. Ce gain de 85 % mesure la sensibilité locale du noyau sous les hypothèses du modèle. La discrimination obtenue sur les cotations se lit dans le tableau des 42 contrats. [Atkinson et Fedorov, plans de discrimination](https://doi.org/10.1093/biomet/62.1.57)
5. Trois plis internes réestiment les forwards, les deux noyaux et leur correction marginale avec les mêmes degrés de liberté et trois initialisations par vitesse. On compare deux pondérations et trois parts du noyau affine, 0,35, 0,65 et 0,90. Après un filtre à 5 % de la meilleure perte robuste moyenne, on maximise l’excédent de classements exclusifs en faveur de la vitesse sélectionnée dans ces plis. Le fichier `validation_interne.csv` permet de refaire le choix. Les plis préfèrent 120/an, une part de 0,35 et la pondération optimisée. Chaque prévision principale est enregistrée avant la confrontation avec son carnet réservé.
6. La correction commune est une loi marginale discrète de moyenne un, calibrée en conservant la convexité et l’ordre calendaire. Elle ajuste les deux profils de façon symétrique. Une vérification autorise une grille différente pour chaque vitesse. La variante à paniers impose en plus une égalité de prix entre le noyau et la surface hybride pour des portefeuilles précisément énumérés dans le rapport.

La sélection principale obtient une distance moyenne au carnet de **3,10 et 2,73 points**, contre **4,34 et 3,99 points** pour les témoins antérieurs. Les calibrages de discrimination ont des compromis propres. À un jour, l’erreur absolue de skew du modèle `VanillesPaniers_120` est de **0,410**, contre **0,141** pour `EtenduLimite`. Les modèles de discrimination conservent la construction asymptotique à exposant 0,25 sous la première échéance. L’amplitude s’appuie sur leur propre pente d’apprentissage.

## Paniers et certificat exact

Pour chaque échéance possédant au moins quatre strikes d’apprentissage des deux côtés du forward, on prend les options OTM disponibles dans la bande $|\log(K/F)|\leq0,10$. Les poids positifs sont proportionnels à $\Delta K/K^2$ avec quadrature trapézoïdale aux bornes et sont normalisés pour sommer à un. Ces portefeuilles finis de vanilles ont des bornes calculables par somme pondérée des bids et des asks. Les quatre paniers de novembre contiennent respectivement 84, 8, 5 et 17 strikes pour les échéances des 25 et 27 novembre et des 2 et 16 décembre. On n’introduit aucun prix de swap de variance. Les deux noyaux placent le prix de chacun des quatre paniers d’apprentissage à l’intérieur de ses bornes. La contrainte porte sur les prix préservés par l’ajustement des smiles. [Pondération des primes par strike dans la méthodologie de Cboe](https://cdn.cboe.com/resources/vix/VIX_Methodology.pdf)

Pour les prévisions $P_{104,i}$ et $P_{120,i}$, un vecteur latent de prix $z$ reçoit le score différentiel

$$D(z)=\sum_i w_i\frac{(P_{104,i}-z_i)^2-(P_{120,i}-z_i)^2}{s_i^2}.$$

Le signe positif favorise 120/an. Le protocole utilise $s_i=\max((ask_i-bid_i)/2,\text{tick}_i,10^{-4}F_i)$. Pour $n_g$ contrats réservés à l’échéance $g$, chaque contrat a le poids $w_i=\min(8,n_g)/(n_g\sum_h\min(8,n_h))$. Sur une autre séance, l’export oriente la différence comme « rival moins vitesse retenue sur l’apprentissage ». $D$ est affine en $z$. Sur la seule boîte bid–ask, les extrêmes s’obtiennent aux sommets. Les quatre paniers donnent alors [−0,001202 ; 0,156025] sur le test. L’information de forme est déterminante pour conclure au signe positif du score sur le panel du 24 novembre.

Les prix des puts sont ramenés aux calls par parité aux forwards et facteurs d’actualisation du protocole. On impose les bornes de prix, la décroissance, les spreads verticaux admissibles et la convexité dans chaque échéance, en incluant le call de strike zéro. Ces contraintes valent sur la grille des strikes observés. Elles ne supposent ni synchronisation individuelle des cotations ni indépendance statistique des strikes. L’interprétation comme valeurs simultanées est conditionnelle à ces quotes de fin de séance et aux forwards utilisés.

Pour certifier le calcul, soit $x$ le vecteur des calls normalisés, $l\leq x\leq u$ leurs bornes, $Ax\leq b$ la forme et $D(x)=c_0+c^\top x$. Pour tout multiplicateur $\lambda\geq0$, poser $r=c+A^\top\lambda$. Une borne inférieure est

$$c_0-\lambda^\top b+\sum_i\min(r_i l_i,r_i u_i).$$

La même formule appliquée à $-D$ borne le maximum. Le vérificateur utilise des fractions exactes pour les décimaux des prix et paramètres enregistrés, les multiplicateurs rationnels et les contraintes. Il contrôle deux vecteurs rationnels admissibles, puis arrondit les bornes vers l’extérieur. L’intervalle ainsi construit est déterministe. Il décrit la sensibilité du classement à l’intérieur des fourchettes. Il n’a pas d’interprétation fréquentiste.

## Combien d’ambiguïté les surfaces peuvent-elles absorber ?

On laisse varier, pour chaque vitesse et à paramètres physiques ajustés, les 275 ordonnées de sa grille sous les contraintes de forme. La perte d’apprentissage est la moyenne pondérée des distances aux fourchettes divisées par $s_i$. Ses minima sont 0,02831 et 0,02897. Les témoins de cette section acceptent une marge de **0,05** au-dessus du plus élevé de ces minima. Leurs pertes obtenues sont 0,03876 et 0,03881. Ce budget est un choix de sensibilité explicite.

En optimisant la proximité des modèles sur **505 strikes et échéances théoriques décidés sans les carnets de test**, on trouve deux jeux cohérents de marginales. Les prix de ces deux témoins sur les **42 vrais contrats** diffèrent d’au plus **0,00720 point**, soit au maximum **0,02855 demi-fourchette**. Pour chaque contrat pris séparément, 41 carnets sur 42 admettent même un prix commun aux deux enveloppes calculées avec ce budget. Les choix de grilles qui atteignent un prix commun peuvent varier d’un contrat à l’autre. Le double témoin sur 505 nœuds établit séparément une proximité simultanée sur les 42.

Les résultats complets des deux séances sont dans `reference_vanilles`. Le CSV autonome `TXO_42_options_demi_vies.csv` est en UTF-8 avec séparateur point-virgule et virgule décimale. Il conserve bid, ask, prix des deux vitesses et catégories par contrat pour la comparaison précédente et les deux nouvelles spécifications.
