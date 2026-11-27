# Recalibrage TXO par contrat

Les deux vitesses rapides de retour à la moyenne sont 104,8/an (A, demi-vie de 2,4141 jours calendaires) et 120/an (B, 2,1083 jours). Le 24 novembre 2026, deux des 42 fourchettes réservées admettent seulement B. Dans les deux cas, un autre calibrage admissible fait disparaître cette exclusivité.

| Contrat du 16 décembre 2026 | Bid | Ask | Prix A | Prix B | Marge nette | Marge visée | Même verdict après omission d’un pli de validation |
|---|---:|---:|---:|---:|---:|---:|---:|
| Put 37 000 | 530 | 535 | 545,5793 | 534,7388 | 0,2612 | 0,50 | 1 sur 3 |
| Call 49 200 | 107 | 135 | 135,3261 | 133,9468 | 0,3261 | 0,25 | 3 sur 3 |

La marge nette est la plus petite des deux distances suivantes, celle du prix intérieur au bord le plus proche et celle du prix extérieur à la fourchette. L’exclusivité brute compte dès qu’un seul prix appartient à l’intervalle fermé. Les seuils de validation s’appliquent aux prix prévus. Les bid et ask proviennent du relevé d’origine.

| Calibrage du 24 novembre | Les deux dans le carnet | A seul | B seul | Aucun | RMSE A au milieu, points | RMSE B au milieu, points |
|---|---:|---:|---:|---:|---:|---:|
| Témoins initiaux à l’origine du compte de 25 | 25 | 0 | 0 | 17 | — | — |
| Noyaux profilés et correction commune, poids du noyau de 35 % | 34 | 0 | 0 | 8 | 78,55 | 79,55 |
| Poids communs à tous les contrats choisis sur validation interne | 33 | 0 | 3 | 6 | 81,20 | 77,16 |
| **Recalibrage local** | **33** | **0** | **2** | **7** | **79,66** | **78,49** |

Parmi les 25 doubles acceptations initiales, 23 restent doubles. Le call 49 200 admet uniquement B. Sur le call 44 000 du 27 novembre, les deux cours dépassent l’ask. Le put 37 000 appartenait aux 17 contrats où les deux estimations initiales sortaient du carnet. Les poids globaux donnent aussi B seul sur le call 46 000 de décembre. Dans son voisinage de validation, leur erreur de carnet augmente de 9,77 % pour A et de 7,50 % pour B, au-delà du plafond local de 5 %.

## Préférence pour tout prix de marché admissible

Quand le prix de marché est inconnu dans une fourchette, le classement de deux estimations par distance change en leur milieu. Les fourchettes des autres strikes de la même échéance peuvent restreindre les prix admissibles d’un contrat par les bornes de prix, les spreads verticaux et la convexité des calls. Chaque borne employée dispose d’un certificat dual rationnel. Un vecteur de prix rationnel réalisable est joint pour chaque échéance. Cette lecture conjointe suppose que les fourchettes sont compatibles avec une même surface. Le fichier quotidien ne donne pas l’heure individuelle de chaque bid et ask.

Pour la paire de prévisions choisie, un prix est systématiquement plus proche sur 9 contrats, dont 8 pour B et 1 pour A. En autorisant tous les poids continus des cinq variantes respectant les budgets, cette préférence tient sur les six contrats suivants. Les bornes sur les pondérations sont numériques. La dernière colonne compare aussi les six paires archivées de cette séance, y compris les témoins initiaux.

| Échéance | Option | Préférence uniforme pour les pondérations admissibles | Accord des six paires archivées |
|---|---|---|---|
| 27/11/2026 | Call 44 000 | B | Non |
| 16/12/2026 | Put 32 000 | A | Non |
| 16/12/2026 | Put 37 000 | B | Non |
| 16/12/2026 | Call 41 400 | B | Oui |
| 16/12/2026 | Call 41 500 | B | Oui |
| 20/01/2027 | Call 50 000 | B | Non |

Pour le call 41 500, les autres strikes limitent le prix compatible à environ 1 549 au plus, dans un carnet brut allant de 1 380 à 1 790. B à 1 553,77 est alors systématiquement plus proche que A à 1 561,52. Les deux cours entrent dans le carnet brut. Pour le call 41 400, les deux dépassent l’ask de 1 580. Sur le call 49 200, un prix compatible très voisin de 135 peut être plus proche de A malgré son dépassement de l’ask.

Une recherche a posteriori autorise ensuite chaque contrat à choisir librement sa pondération continue parmi les mélanges admissibles, en connaissant le carnet cible et en relâchant le raccord en strike. Une exclusivité avec la marge visée est accessible pour au plus 3 des 42 contrats dans cette famille, dont un seul des 25 doubles acceptations initiales. Les trois sont le put 37 000 et le call 49 200 de décembre, et le call 50 000 de janvier. Sur chacun des 42 contrats, les poids admissibles empêchent de conclure à une exclusivité invariante. Les cours du noyau profilé fournis dans le JSON donnent un témoin explicite pour les deux exclusivités nominales.

Sur la séance du 15 novembre 2024, la même procédure donne 23 doubles acceptations, 1 contrat pour B seul et 16 doubles rejets sur 40. Le call 24 500 du 18 décembre 2024 donne 71,6723 et 72,1000 pour un carnet de 72 à 80. Les deux séances avaient déjà été étudiées dans le projet. L’évaluation est rétrospective.

## Choix des poids et contrôle de sensibilité

1. Le partage historique réserve les strikes par série, ensemble pour call, put, jour et nuit. Les forwards de parité, le noyau et les corrections s’estiment sur les strikes autorisés. Le 24 novembre, l’apprentissage final compte 140 options de jour et 79 de la séance de nuit antérieure. Les trois plis internes donnent 133 prévisions de jour hors pli. Avant le gel, les contrats cibles interviennent par leur éligibilité selon la règle d’origine et leur géométrie.
2. Chaque vitesse admet cinq bases. Les deux premières utilisent un noyau dont les paramètres auxiliaires sont réestimés à cette vitesse, avec ou sans correction commune. Les deux suivantes utilisent les paramètres du pilote calibré à la moyenne géométrique des vitesses, avec ou sans cette correction. La cinquième réestime le noyau sous la contrainte que la somme des variances instantanées lente et rapide de chaque séance reste celle du pilote. La correction commune donne 35 % au noyau et 65 % à la loi marginale auxiliaire.
3. Pour chaque contrat, les options de validation sont pondérées par proximité en logarithme de maturité (largeur d’un doublement) et en log-moneyness standardisée par 0,35 fois la racine de la maturité (largeur de 0,75 unité). Le noyau gaussien reçoit 90 % du poids et la pondération initiale par échéance 10 %. Une seule pondération des cinq bases s’applique aux deux hypothèses pour ce contrat. Les 1 001 combinaisons au pas de 0,1 sont énumérées. Le critère maximise la fréquence locale pondérée d’options de validation où un seul prix entre avec marge, quel que soit le sens. La marge visée est le minimum entre le dixième du spread entier et le quart du pas de cotation applicable au milieu.
4. Pour chaque vitesse, l’écart absolu au milieu et la distance au carnet, rapportés à l’échelle de chaque contrat, sont moyennés sur la validation entière et sur le voisinage. Chaque plafond vaut 105 % de la perte correspondante de la référence profilée. À fréquence égale, la somme des pertes locales départage les candidats. Un programme linéaire conserve autant que possible les poids locaux en les rapprochant individuellement de la référence pour satisfaire les bornes de prix, les spreads verticaux et la convexité par échéance sur tous les strikes cotés des deux surfaces. La portée du contrôle est cette grille finie.
5. Après le gel des prévisions, des programmes linéaires calculent les prix extrêmes sur tout le simplexe continu sous les mêmes plafonds. Pour la préférence uniforme, ils calculent aussi les extrêmes de la différence des prix et du milieu des deux prévisions sous une pondération commune aux deux vitesses. La relaxation autorise les pondérations contrat par contrat et omet le raccord, ce qui rend le test de robustesse conservateur. L’omission d’un pli à la fois refait la sélection des poids et le raccord avec les bases finales maintenues.

L’objectif de la procédure est la persistance. Sur le premier tenor où le skew des strikes réservés peut être estimé, l’erreur absolue passe de 0,4261 à 0,4482 pour A et de 0,4272 à 0,4262 pour B face à la référence profilée. La commande `limites` reproduit l’étude spécifique du skew à maturité tendant vers zéro.

## Exécution sous Windows

Extraire le ZIP et ouvrir PowerShell dans le dossier de `Lancer.py`. Le lanceur utilise Python 3.12 x64 et des wheels pip. CUDA utilise le moteur CuPy. La livraison a été recalculée avec NumPy sur CPU. Chaque recalibrage demande un dossier de sortie neuf.

```powershell
py -3.12 .\Lancer.py par-contrat --backend cuda --arch 86 --snapshot .\data\20261124.csv.gz --out .\runs\contrats_20261124
py -3.12 .\Verifier_contrats.py .\runs\contrats_20261124
```

Pour le mode CPU, remplacer `--backend cuda --arch 86` par `--backend cpu`. Pour la seconde séance, remplacer `20261124` par `20241115` dans le nom de la capture et celui de la sortie. L’option `--vitesses 104.8 120` permet de spécifier la paire. La première colonne de prix correspond à la plus petite vitesse.

Le vérificateur ci-dessous utilise la bibliothèque standard pour relire les fichiers TAIFEX, les strikes, les prévisions gelées et les certificats rationnels. L’option `--recalculer` revalorise aussi les bases, refait la sélection et résout à nouveau les programmes linéaires. Pour cette option, utiliser le Python dont le lanceur affiche le chemin.

```powershell
py -3.12 .\Verifier_contrats.py .\reference_contrats\20261124
.\.venv-heston-py312\Scripts\python.exe .\Verifier_contrats.py .\reference_contrats\20261124 --recalculer
py -3.12 .\Generer_archive.py --out ..\HestonImproveSmileVolatility-source.zip
```


## Fichiers du résultat

- `Contrats_TXO.csv` fournit les deux cours, le bid, l’ask, les verdicts et les intervalles de chaque option. Encodage UTF-8 avec BOM, séparateur point-virgule, décimales françaises.
- `calibrage.json` contient les paramètres des bases, les diagnostics de convergence et les prévisions hors pli.
- `previsions_gelees.json` enregistre les prix et les pondérations avant l’évaluation. `bilan.json` contient les empreintes, les agrégats et les mesures de skew.
- `contrats.json` donne les bornes numériques, les omissions de plis et les autres paires archivées disponibles. `certificats_prix.json` permet de vérifier les bornes par contrat sur le prix de marché en arithmétique rationnelle.

Données quotidiennes de la Taiwan Futures Exchange, Securities and Futures Bureau, Financial Supervisory Commission. Les captures, leur licence et leurs empreintes sont fournies. [Cotations officielles](https://data.gov.tw/en/datasets/11320) · [Attribution et provenance](../data/ATTRIBUTION.md)
