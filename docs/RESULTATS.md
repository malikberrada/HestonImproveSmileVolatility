# Résultats sur les options TXO

Le 24 novembre 2026, le modèle choisi sur les plis internes, **EtenduEcheances**, obtient une RMSE inférieure à Heston sur **les quatre échéances** de la séance régulière. La RMSE par rapport au milieu des fourchettes est de **78,51 points** sur les 42 cotations réservées, contre **114,29** pour Heston et **81,48** pour le modèle régularisé précédent. Les trois calculs portent sur les mêmes cotations et les mêmes forwards. Le gain sur Heston est de 35,78 points, soit 31,30 %.

## Séance régulière du 24 novembre 2026

| Échéance | Options de test | Heston | Complet précédent | Complet à horloges | Modèle sélectionné | Baisse face à Heston |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2026-11-25 | 17 | 36,12 | 23,82 | 21,24 | 18,58 | 48,6 % |
| 2026-11-27 | 5 | 44,80 | 63,81 | 35,30 | 30,28 | 32,4 % |
| 2026-12-16 | 16 | 93,86 | 74,39 | 82,79 | 74,19 | 21,0 % |
| 2027-01-20 | 4 | 306,35 | 200,18 | 186,67 | 200,22 | 34,6 % |

La version à horloges des facteurs conserve une dynamique affine et donne **79,12 points**, avec quatre victoires. La version sélectionnée par validation interne associe le complet affine à une grille convexe de prix d’options. Son erreur absolue moyenne est de 36,87 points. Elle place 32 prix sur 42 dans les fourchettes, contre 22 pour Heston. Les 25 novembre et 16 décembre comptent 33 des 42 contrats. Les échéances du 27 novembre et du 20 janvier ne comptent que cinq et quatre observations.

## Rôle des règlements et du choix de modèle

| Modèle | RMSE globale | RMSE du 27 novembre | Échéances gagnées face au Heston initial |
| --- | ---: | ---: | ---: |
| Heston initial | 114,29 | 44,80 | référence |
| Heston avec les mêmes règlements | 122,07 | 53,84 | 2/4 |
| Complet régularisé précédent | 81,48 | 63,81 | 3/4 |
| Nouvelle sélection limitée aux cotations | 78,67 | 65,95 | 3/4 |
| Complet à deux horloges | 79,12 | 35,30 | 4/4 |
| Modèle sélectionné | 78,51 | 30,28 | 4/4 |

La version sélectionnée utilise **164 règlements officiels** sur des strikes d’apprentissage. Chaque règlement est compris dans la plage des strikes couverts par les carnets du pli courant. L’unique strike coté de janvier ne permet pas d’en délimiter une. Le poids des règlements est 4 et la pénalité de la projection vaut 0,3. En retirant les règlements de l’estimation et de la sélection, l’erreur globale reste de 78,67 points, mais l’échéance du 27 novembre remonte à 65,95 points. Les règlements contribuent donc au résultat sur cette échéance peu liquide. Les méthodes internes de l’exchange pour établir ces règlements ne sont pas observées.

Les 134 cotations d’apprentissage et le découpage externe proviennent de la version précédente. Trois paires call-put qui déterminent le forward du 27 novembre restent disponibles dans chaque pli interne. Sept des huit strikes d’apprentissage admissibles de cette série ont ainsi fourni des résidus de validation. La règle choisit une seule variante pour toute la date. Les fichiers par contrat permettent de vérifier les comparaisons. [RMSE appariées](../reference/comparaison_rmse.json) · [Sélection par plis](../reference/market/2026-11-24/calibrage_echeances.json)

## Portée du résultat et contrôles supplémentaires

Ce développement a réutilisé les résultats du 24 novembre. Le premier essai, dont tous les paramètres avaient été figés avant le calcul des prix de test, donnait 32,45 points le 27 novembre et 503,15 le 20 janvier. Ce diagnostic a motivé la restriction des règlements à la plage de strikes d’apprentissage. Les pénalités, les paramètres et la famille retenue de la seconde version ont été réestimés sur les seuls plis d’apprentissage. Le **4/4 du 24 novembre** est une comparaison exploratoire sur une séance déjà examinée. [Premier essai](../reference/premier_essai.json) · [Paramètres et surfaces figés](../reference/market/selection_echeances.json)

Le contrôle sur la **séance nocturne du 24 novembre**, effectué après fixation de la méthode, utilise d’autres carnets du même jour. Les 79 cotations d’apprentissage servent au calibrage, les 24 autres au test. À 05 h à Taipei, les règlements de la séance régulière à venir sont écartés. La méthode sélectionne les horloges et donne **9,26 contre 15,49 points** pour Heston. Les deux échéances évaluables comptent respectivement 23 contrats et un seul. Ce contrôle complète l’expérience du marché ordinaire. Une validation sur une date ultérieure reste à faire. [Contrats et résultats nocturnes](../reference/night/results.json)

Sur la séance régulière du **15 novembre 2024**, la méthode obtient également quatre victoires en RMSE, 26,17 points sur 40 observations contre 35,16 pour Heston. Une des quatre échéances n’a qu’un contrat de test. Cette séance faisait partie des données du projet.

## Autres critères et transfert

En calibrant directement sur les écarts quadratiques en points, le modèle régularisé antérieur donne 78,04 contre 88,26 pour Heston sur le panel de 2026. Le modèle diffusif à deux facteurs calibré en points obtient 65,94. Ces objectifs sont distincts du classement par échéance ci-dessus. Les études de transfert structurel de 2024 à 2026 continuent à porter sur Heston, DeuxFacteurs, Etendu et EtenduReg. Chaque surface de la nouvelle procédure est estimée à partir du train de la séance considérée. [Calibration en points](../reference/points/metrics.csv) · [Calibration par spreads et transfert](../reference/market/metrics.csv)

## Contrôles numériques

Le recalcul indépendant compare 40 prix aux tables de référence. Il intègre les équations de Riccati par DOP853, applique une deuxième inversion de Fourier et, pour la grille convexe, valorise le payoff à partir des probabilités extraites des différences de pente. L’écart maximal est inférieur à 5,1 × 10⁻⁸ point. Les contrôles de bornes, convexité et spreads verticaux passent sur les grilles publiées. Le test de masquage remplace bid, ask, volume et règlement de chaque strike externe et vérifie toutes les entrées d’apprentissage. [Contrôles de prix](../reference/validation_prix_ode.json) · [Données et licence](../data/ATTRIBUTION.md) · [Modèle](MODELE.md)
