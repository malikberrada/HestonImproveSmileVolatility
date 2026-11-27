# Dynamique, prix et identification

## Deux horizons de variance

Sous la mesure risque-neutre, chaque facteur $V_i$, pour $i\in\{s,f\}$, suit une dynamique CIR,

$$dV_i=\kappa_i(\theta_i-V_i)dt+\xi_i\sqrt{V_i}\,dB_i.$$

Les innovations du rendement continu sont $\sqrt{V_s}dW_s+\sqrt{V_f}dW_f+\sqrt{b(t)}dW_e$. Chaque paire $(W_i,B_i)$ a une corrélation $\rho_i$. Les deux paires et $W_e$ sont mutuellement indépendants. L’ordre $\kappa_s<\kappa_f$ fixe les étiquettes. Les demi-vies valent $\log(2)/\kappa_i$ années. La variance diffusive future attendue est

$$\sum_{i=s,f}\left[\theta_i+(V_{i,t}-\theta_i)e^{-\kappa_i u}\right]+b(t+u).$$

Deux écarts initiaux de signes opposés permettent un extremum intérieur. Une annonce datée $e$ contribue $b_e(t)=(1-\alpha)s_e^2\,\mathbf1_{[e-\Delta,e)}(t)/\Delta$, où $\Delta$ se mesure en années. Elle produit aussi un saut indépendant du log-prix de loi normale, de variance $\alpha s_e^2$ et de moyenne $-\alpha s_e^2/2$. La somme des $b_e$ donne $b$. Les annonces partagent une amplitude $s_e$. L’intégration utilise la durée exacte restant dans chaque fenêtre et l’indicatrice $t<e\le T$. Les réglages fournis sont un créneau de deux jours calendaires et $\alpha=0{,}75$. Pour une échéance qui couvre toute la fenêtre, les deux composantes gaussiennes ont le même effet sur les vanilles à variance totale donnée. Le partage est fixé.

Hors fenêtres, la corrélation entre rendement continu et innovation de la variance totale vaut

$$\frac{\rho_s\xi_s V_s+\rho_f\xi_f V_f}{\sqrt{(V_s+V_f)(\xi_s^2 V_s+\xi_f^2 V_f)}}.$$

À variance totale identique, changer la composition des facteurs peut modifier le skew. [Christoffersen, Heston et Jacobs, 2009](https://doi.org/10.1287/mnsc.1090.1065)

## Sauts et skew court

Le premier processus de sauts est un Lévy indépendant, tempéré, à sauts négatifs, de densité $C e^{-G|x|}|x|^{-1-Y}\mathbf1_{x<0}$. Pour $C>0$ et $1<Y<2$, son activité et sa variation sont infinies, sa variance finie. Son cumulant par an est compensé pour la martingale du cours normalisé,

$$\psi(z)=C\Gamma(-Y)\left[(G+z)^Y-G^Y-z\{(G+1)^Y-G^Y\}\right].$$

Avec une composante brownienne instantanée strictement positive, de petits sauts asymétriques de type stable permettent un skew ATM divergent d’ordre $T^{(1-Y)/2}$ hors date d’annonce. Ce mécanisme existe déjà dans le sous-modèle à diffusion constante. La pente est prise par rapport au log-strike forward. Le cas $C=0$ éteint cette source de singularité. Le test numérique utilise des paramètres de démonstration. Des données journalières ne mesurent pas une limite à quelques secondes. [Figueroa-López et Ólafsson, 2016](https://doi.org/10.1007/s00780-016-0313-3)

Le second processus est un processus de Cox d’intensité $\ell V_f$, de marques $J=-E$ avec $E\sim\mathrm{Exp}(\eta)$. Sa fréquence varie avec la composition de la variance. Les marques et le mécanisme Poisson de base sont indépendants des browniens. La contribution compensée au cumulant, par unité d’intensité, vaut

$$h(z)=\frac{\eta}{\eta+z}-1+\frac{z}{\eta+1}=\frac{z(z-1)}{(\eta+1)(\eta+z)}.$$

Les cumulants de saut s’annulent en $z=0,1$. Les choix $G=18$ et $\eta=20$ limitent le nombre de paramètres libres. Une marque de Cox produit ainsi une baisse logarithmique moyenne de 5 %. L’intensité se mesure en événements par an.

## Transformée et calcul natif

Pour une échéance de longueur $T$ en années, $X=\log(S_{t+T}/F_{t,t+T})$. Sous portage déterministe, $M(z)=\mathbb E_t[e^{zX}]$. Poser $a=(z^2-z)/2$, $a_s=a$ et $a_f=a+\ell h(z)$. Les équations de Riccati sont

$$D_i'=a_i+(\rho_i\xi_i z-\kappa_i)D_i+\tfrac12\xi_i^2D_i^2,\qquad A_i'=\kappa_i\theta_iD_i,\qquad D_i(0)=A_i(0)=0.$$

Le log-moment est $\sum_i(A_i+D_i V_{i,t})+T\psi(z)+a\,s_e^2 H$, où $H$ est l’exposition aux annonces, déjà pondérée par $\alpha$. La formule fermée est évaluée sur la droite $z=1/2+iu$. Le moteur soustrait la transformée de Black à volatilité 25 % et rajoute son prix exact. La quadrature Gauss-Legendre utilise neuf bandes de fréquence avec $u$ proportionnel à $1/\sqrt T$. La validation subdivise les bandes et prolonge la queue. Un écart supérieur à 0,05 unité de spread normalisé arrête la publication de la variante concernée. Les contrôles incluent bornes de prix, spreads verticaux et convexité sur les strikes observés.

Le moteur CuPy évalue les formules FP64 du noyau CUDA original. Le moteur CPU les évalue avec NumPy en double précision. Une transformée sert à tous les strikes d’une même échéance pour un même candidat. Les phases, poids et buffers restent en mémoire pendant le calibrage. Un noyau CUDA évalue les transformées. Le second répartit les intégrales par contrat et candidat avec réduction par warp. Le Jacobien utilise des différences finies groupées. Le solveur TRF tourne sur l’hôte. Le benchmark chronomètre le chemin complet d’un lot déjà initialisé, y compris les transferts de paramètres et de prix.

## Prix observés et fonction objectif

Un hash du couple série-strike réserve environ un cinquième des strikes avant l’estimation du forward. Call et put de même strike restent ensemble. Par échéance, le forward est la médiane pondérée de $K+(C_{mid}-P_{mid})/D$ sur au moins trois paires d’apprentissage. Les poids sont inversement proportionnels au carré de la somme des spreads, avec plancher de deux points sur cette somme. Si les paires manquent, le moteur utilise le règlement d’un future TX ou mini-MTX de même série le même jour. L’audit précise la source et les exclusions. Le taux continu de référence est 2 %, avec ACT/365. L’emploi du future comme forward suppose un effet de convexité négligeable.

Une option OTM par strike est retenue. Les critères sont le volume positif, un carnet bilatéral valide, le bid sous le plafond de non-arbitrage, $|\log(K/F)|\le 0{,}25$ et un spread d’au plus 60 % du mid. Les dernières cotations de contrats différents peuvent être asynchrones. Le règlement réel des TXO utilise la moyenne des trente dernières minutes. Le moteur approxime cette moyenne par un niveau terminal associé au forward de la série. Cette convention peut compter près de l’échéance.

Le critère `market` égalise le poids des échéances. Pour chaque option, $s_i$ est le maximum du demi-spread, du tick et de $10^{-4}F$. Avec $e_i=(P_i-mid_i)/s_i$, la perte par option est $2(\sqrt{1+e_i^2}-1)$. Le critère `points` minimise la moyenne de $(P_i-mid_i)^2$ avec poids égaux par contrat. La RMSE normalisée publiée utilise toujours $s_i$. L’erreur de volatilité implicite est exprimée en points de volatilité avec le nombre de mid et de prix modèles inversibles.

Le programme présélectionne les départs dans un hypercube latin de graine fixe, puis lance six optimisations TRF bornées. Il inclut une initialisation issue du modèle plus simple. Les vitesses, les échelles de variance et les vol-of-vol utilisent des coordonnées logarithmiques. Les bornes du modèle Heston de référence couvrent l’intégralité de la plage de variance agrégée des deux facteurs.

| Paramètre | Heston | Facteur lent | Facteur rapide |
|---|---:|---:|---:|
| Variance initiale et moyenne | 0,0001–2,4 | 0,0002–0,6 | 0,0002–0,6 |
| Vitesse par an | 0,03–300 | 0,12–7,9 | 8–120 |
| Vol-of-vol | 0,02–10 | 0,035–6 | 0,035–6 |
| Corrélation | −0,995–0,995 | −0,985–0,985 | −0,985–0,985 |

Le modèle complet ajuste aussi $C\in[0,0{,}095]$, $Y\in[1{,}1,1{,}85]$, $\ell\in[0,300]$ et $s_e\in[0,0{,}065]$ si le train couvre une annonce ou sa fenêtre. La dynamique CIR reste non négative. Le calibrage autorise les paramètres pour lesquels zéro est accessible.

## Régularisation et information des prix

**EtenduReg** ajuste la même dynamique de prix et de variance que le modèle étendu libre. La calibration `market` optimise la perte robuste par spreads décrite plus haut et ajoute deux pénalités. La première porte sur les paramètres structurels. La seconde rapproche les prix du modèle complet de ceux d’une diffusion à deux facteurs estimée sur les carnets d’apprentissage. Ce second terme stabilise par exemple le niveau des prix autour du forward lorsque les observations d’une échéance couvrent peu de strikes.

Soit $L_0$ la perte de marché du modèle complet libre sur le train courant, avec un plancher numérique de $10^{-12}$. Soient $u$ les paramètres ramenés au cube unité et $u^0$ les valeurs de référence de `hr/native.py`. L’objectif du modèle régularisé vaut

$$
L_{\mathrm{market}}(u)
+\frac{\lambda L_0}{d}\sum_{j\in\mathcal S}\left(\frac{u_j-u_j^0}{0{,}25}\right)^2
+\frac{\gamma L_0}{m}\sum_{a\in\mathcal A}\left(\frac{P_u(a)-P_{\mathrm{pilote}}(a)}{s_0}\right)^2 .
$$

$\mathcal S$ contient les $d$ composantes structurelles libres. Les deux variances courantes interviennent dans les prix et sont exclues de la première pénalité. Le pilote ajuste dix paramètres de diffusion par moindres carrés en points. Chaque cotation reçoit un poids proportionnel à $1/(s_i+\operatorname{médiane}(s_i))$. L’échelle $s_0$ est le maximum de la RMSE en points du pilote sur son train et de la médiane des $s_i$ de ce train.

Chaque échéance d’apprentissage fournit cinq contrats de référence. Leurs log-strikes valent $xq(T)$, avec $x\in\{-1{,}25,-0{,}625,0,0{,}625,1{,}25\}$, $q(T)=\min(0{,}20,\sqrt{I(T)})$ et $I(T)$ la variance intégrée attendue des deux facteurs du pilote. Les forwards et facteurs d’actualisation proviennent du train du pli. Les prix de référence sont calculés par le moteur natif au forward et dans les deux ailes. $m$ est le nombre total de ces contrats.

Les trois plis internes sont définis par un hash du couple série-strike à l’intérieur du train externe. À chaque pli, le programme reconstruit les forwards, recalibre la diffusion pilote et le modèle libre, puis ajuste dix couples de poids avec deux initialisations. La grille est $\lambda\in\{0{,}1,1\}$ et $\gamma\in\{0,0{,}1,1,10,100\}$. Le choix minimise $\sqrt{\sum_j\mathrm{SSE}_j/\sum_j n_j}$ en points sur les cotations des trois plis de validation. Le fit final recalcule le pilote et ajuste les paramètres sur tout le train externe. Les tables de validation, les paramètres du pilote et ses prix sur la grille sont dans `regularization` du fichier `results.json`. Un nombre insuffisant de cotations dans un pli déclenche le repli explicite sur le modèle libre.

Le mode `--objective points` et le mode historique `--objective market --market-regularization legacy` emploient uniquement la pénalité structurelle. Ils comparent $\lambda\in\{0,0{,}01,0{,}1,1,10\}$ et retiennent le poids le plus élevé dont la perte moyenne sur les trois plis est à une erreur standard empirique du minimum. Les poids des deux procédures répondent à des critères de sélection différents.

La SVD porte sur le Jacobien des prix divisé par $s_i\sqrt n$, en coordonnées normalisées. Le seuil de rang vaut $10^{-4}$ de la première valeur singulière. Les profils `Etendu` fixent successivement une coordonnée et réoptimisent les autres. Les valeurs de grille à moins de 5 % du minimum exploré fournissent des témoins de compatibilité relative. Les colonnes `sample_price_min/max` décrivent les témoins effectivement calculés. La SVD et la grille sont des diagnostics locaux. Les bornes globales et les probabilités de couverture exigeraient d’autres hypothèses. Pour `EtenduReg`, la SVD évalue l’information des cotations seules. [Cui, del Baño Rollin et Germano, 2017](https://arxiv.org/abs/1511.08718)

Dans le transfert chronologique, les paramètres structurels de la séance précédente sont figés. Seules les variances initiales sont estimées sur les strikes d’apprentissage de la nouvelle séance, avec les forwards disponibles ce jour-là. Les strikes réservés mesurent alors la qualité du transfert. Les entrées contemporaines font partie de cette expérience.

## Calibrage par échéance

Les nouvelles variantes utilisent comme noyau le modèle complet régularisé `EtenduReg`. Deux familles sont ajustées à chaque séance. Une seule famille et un seul couple de pénalités sont choisis pour toutes les échéances. Les règlements des options TXO peuvent servir d’observations auxiliaires. Ils sont tirés du même rapport officiel que les fourchettes.

**Horloges des facteurs.** Soit $A_j(T)=\int_0^T c_j(t)\,dt$ pour chacun des facteurs $j=s,f$. Les vitesses $c_j$ sont positives, constantes entre deux maturités d’apprentissage et bornées entre 0,15 et 4. Après la dernière échéance calibrée, les vitesses reprennent la valeur 1. Chaque facteur CIR et sa contribution au rendement sont évalués en temps $A_j$. Le processus de Cox suit l’horloge du facteur rapide. Les petits sauts tempérés et les événements datés suivent le temps calendaire. À maturité fixée, la loi est obtenue en multipliant $(v_j,\theta_j,\kappa_j,\xi_j)$ par $A_j(T)/T$. Le changement de variable dans le Riccati donne cette identité. Chaque maturité utilise le même moteur natif FP64, la même convention de forward et le même facteur d’actualisation. `EtenduHorloges` conserve une dynamique commune à tous les strikes et à toutes les échéances.

**Mélange de lois marginales.** Le prix de la deuxième famille vaut $0{,}35P_{\mathrm{affine}}+0{,}65P_{\mathrm{grille}}$. Le poids de 35 % a été fixé avant la première évaluation. Les variables de la grille sont les valeurs temps de calls normalisés aux strikes $K/F\in\{0,\exp(0{,}012j),2\}$ pour $j=-26,\ldots,26$. Le call de la branche discrète vaut 1 au strike nul et 0 au strike 2. Les contraintes imposent une valeur temps positive, la convexité en strike et des calls normalisés croissants avec la maturité. L’interpolation est linéaire en strike et en maturité. Avant la première échéance, elle part de la valeur intrinsèque. Après la dernière, la loi auxiliaire est conservée. Les différences de pente donnent les probabilités d’une loi discrète positive de moyenne 1, à la tolérance du solveur. L’ordre calendaire concerne le sous-jacent normalisé sous portage déterministe. La valorisation des vanilles utilise ces marginales. Un produit dépendant de la trajectoire demanderait une spécification jointe supplémentaire pour cette branche.

**Pertes et sélection.** L’algorithme garde les paires de parité indispensables lorsque les contrôles internes risqueraient de supprimer une échéance sans future de repli. À l’intérieur du train externe, les autres strikes d’une série sont distribués entre trois plis. Les forwards sont reconstruits par pli. Le noyau, le pilote et Heston sont recalibrés en retirant de l’entrée brute les cotations et règlements des strikes cachés. Les points de contrôle externes sont exclus des deux côtés, call et put. Pour une série à deux strikes d’apprentissage distincts ou plus, seuls les règlements compris entre leurs strikes extrêmes sont admis. Une série avec un seul strike conserve la contribution des carnets et du noyau. Un échantillonnage déterministe limite les règlements à 41 par série.

Dans chaque famille, les écarts aux milieux sont en points, pondérés pour donner moins de poids aux carnets larges, puis normalisés au sein de chaque échéance. Les groupes avec moins de six cotations ont un facteur de confiance $\min(1,n/6)$. Les niveaux de pénalité sont 0,03, 0,3 et 3. Les poids des règlements sont 0, 0,25, 1, 4 et 16. Les horloges pénalisent les log-vitesses autour de zéro à l’échelle 0,35. La surface discrète pénalise les écarts à la valeur et à la courbure des prix du noyau. OSQP résout ce programme quadratique creux sur CPU. Les prix affines de référence, les évaluations des horloges et les sensibilités de prix utilisent NumPy ou CuPy selon le backend demandé.

Pour chaque série représentée par au moins trois observations en validation interne, le programme calcule le rapport entre la RMSE groupée du candidat et celle du Heston de référence. Il minimise le maximum de ces rapports, puis leur moyenne en cas d’égalité. Le test externe contient aussi les séries insuffisamment représentées en validation interne. Les noms `EtenduEcheances`, `EtenduHorloges`, `EtenduCotations` et `HestonReglements` désignent respectivement le gagnant interne, la meilleure variante affine à horloges, le choix obtenu avec un poids des règlements nul et un Heston à un facteur ajusté aux deux sources selon le poids sélectionné. Les valeurs structurales de `EtenduReg`, la grille d’échéances et les contrôles figurent dans les sorties par date. Une amélioration du prix des vanilles peut coexister avec une faible identification des facteurs ou des sauts.

## Séance nocturne

Avec `--session night`, le programme lit uniquement les cotations TXO de la séance nocturne attribuée à la date du rapport et fixe l’instant de valorisation à 05 h à Taipei. Les forwards de chaque pli utilisent exclusivement la parité sur ses propres cotations d’apprentissage. Les règlements du marché ordinaire sont publiés ultérieurement et sont exclus, y compris ceux des futures. Une échéance sans trois paires de parité admissibles est alors exclue. [Horaires TXO](https://www.taifex.com.tw/enl/eng2/tXO) · [Convention de date de négociation TAIFEX](https://www.taifex.com.tw/enl/eng3/optDailyMarketView)
