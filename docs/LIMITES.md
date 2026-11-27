# Skew à maturité nulle et persistance du facteur rapide

La commande `limites` prolonge la surface TXO sous la première échéance cotée et mesure ce que les prix permettent de dire sur la vitesse rapide. Le calibrage utilise les strikes d’apprentissage. Les strikes réservés servent à l’évaluation. Ces panels historiques avaient déjà servi au développement des versions précédentes. Le moteur s’installe avec pip sous Python 3.12 x64, en NumPy sur CPU ou CuPy sur CUDA 13.

## Rejouer sous Windows

Dans le dossier extrait, la commande suivante rejoue le calibrage réduit à partir de la référence fournie, ajuste le prolongement, calcule deux témoins de persistance et enregistre les résultats dans un nouveau dossier.

```powershell
py -3.12 .\Lancer.py limites --backend cuda --arch 86 --snapshot .\data\20261124.csv.gz --out .\runs\limites_20261124
py -3.12 .\Verifier_limites.py .\runs\limites_20261124
```

L’option `--backend cpu` utilise NumPy. Pour réutiliser ton propre calibrage réduit, ajoute `--fit .\runs\skew_id\results.json`. Les empreintes des cotations et des calendriers et l’heure de séance doivent correspondre. Le modèle exporté s’appelle `EtenduLimite`. Les appels et puts sous le premier terme s’évaluent à l’instant exact du calibrage. Un scénario peut être utilisé si l’exposition au premier terme concorde.

```powershell
py -3.12 .\Lancer.py price --backend cuda --arch 86 --fit .\runs\limites_20261124\results.json --contracts .\examples\limite_courte.csv --out .\runs\prix_courts
py -3.12 .\Lancer.py limites --backend cpu --snapshot .\data\20241115.csv.gz --out .\runs\limites_20241115
py -3.12 .\Lancer.py limites --backend cpu --base .\reference\night --snapshot .\data\20261124.csv.gz --out .\runs\limites_nuit
```

L’option `--exposant 0.5` produit le témoin de skew fini. L’exposant par défaut vaut 0,25. La section suivante démontre les propriétés de ces deux constructions. Le dossier `evidence_limites` contient les diagnostics des trois séances et les paramètres des deux témoins de novembre 2026.

## Ce qui est observé sur TXO

| Séance | Options réservées | RMSE du nouveau modèle (points) | Strikes réservés pour la pente courte | Erreur absolue de pente avec EtenduEcheances | Avec EtenduLimite |
|---|---:|---:|---:|---:|---:|
| 24 novembre 2026, jour, pente à 0,99 j | 42 | 78,6602 | 6 | 0,83769 | 0,14124 |
| 15 novembre 2024, jour, pente à 4,99 j | 40 | 26,5621 | 11 | 0,12991 | 0,02208 |
| 24 novembre 2026, nuit | 24 | 18,6507 | 0 série admissible | — | — |

Les baisses d’erreur de 83,14 % et 83,00 % avaient été obtenues par la version réduite. Les 442 prix calculés sur ces trois panels gardent individuellement le même arrondi au centième que cette version. Le plus grand ajustement numérique de prix vaut 0,000042 point. La séance nocturne permet la comparaison des prix. Elle ne fournit aucune pente de test bilatérale à au moins quatre strikes admissibles. Sur la séance de jour du 24 novembre, les RMSE globales de Heston, d’EtenduEcheances et d’EtenduLimite valent respectivement 114,29, 78,51 et 78,66 points.

## 2. Loi du skew sous la première échéance

Les prix sont normalisés par le forward et le facteur d’actualisation. Le log-strike est $k=\log(K/F)$, le temps $T$ est en années ACT/365 et la volatilité implicite est en décimal. La pente aux échéances observées est la régression des IV sur $k$ pour $|k|\leq 0,025$. La limite ci-dessous concerne la dérivée ponctuelle $S(T)=\partial_k\sigma_{\mathrm{imp}}(0,T)$.

**Construction.** Au premier terme coté $T_1$, soient $c_A,c_G$ les primes normalisées du call ATM pour le noyau affine et pour la grille auxiliaire. Avec le poids affine $w=0,35$, poser $c_1=wc_A+(1-w)c_G$, $m_0=\min(c_A,c_G)/10$ et $t_0=T_1(m_0/c_1)^2$. La construction suppose deux primes strictement positives. À chaque échéance $0<T\leq t_0$, poser $r=T/t_0$ et

$$
m=m_0\sqrt r,\qquad p=(1-m)/2+d r^H,\qquad a=2m/(1-p),\quad b=2m/p .
$$

La loi terminale normalisée est uniforme sur $[1-a,1]$ avec masse $1-p$ et sur $[1,1+b]$ avec masse $p$. Elle est continue, positive et de moyenne un puisque $(1-p)a/2=pb/2=m$. Le call ATM vaut $m$ et la probabilité stricte de finir au-dessus du forward vaut $p$. L’amplitude $d$ vient de la pente $s_1$ ajustée sur le train du premier terme. On prend $-s_1 T_1^{1/2-H}t_0^H/\sqrt{2\pi}$, borné à $[-0{,}20,\;0{,}20]$. Une échéance qui ne renseigne aucune pente reçoit $d=0$. Cette règle ancre l’amplitude de l’extrapolation à une pente observée sur une bande de strikes. Le choix de $H$ reste une hypothèse.

**Preuve de la limite.** Écrire $v=\sigma_{\mathrm{ATM}}\sqrt T$. La formule ATM de Black donne $m=2\Phi(v/2)-1$. À la monnaie, le call normalisé a pour dérivée en $k$ la valeur $-p$. La dérivation implicite de la formule de Black donne

$$
S(T)=\frac{\Phi(-v/2)-p}{\sqrt T\,\phi(v/2)}
=-\frac{d (T/t_0)^H}{\sqrt T\,\phi(v/2)} .
$$

Comme $m\to0$, on a $v\to0$. Dès lors,

$$
\lim_{T\downarrow0}T^{1/2-H} S(T)=-\frac{\sqrt{2\pi}\,d}{t_0^H},\qquad
\lim_{T\downarrow0}\sigma_{\mathrm{ATM}}(T)=\frac{\sqrt{2\pi}\,m_0}{\sqrt{t_0}} .
$$

Si $d\ne0$ et $H<1/2$, la pente diverge avec le signe de $-d$. Pour $H=1/2$ elle admet une limite finie. Si $d=0$, elle est nulle à chaque $T\leq t_0$. Ici, $H$ est un exposant du prolongement des marginales. Cette construction ne postule aucune régularité de trajectoire de la volatilité. Pour le lien général entre digital et pente, voir [Gerhold, Gülüm et Pinter](https://arxiv.org/abs/1310.3061).

**Convexité et calendrier.** En posant $x=K/F$, la valeur temps des deux côtés est $m(1-|x-1|/h)_+^2$, avec $h=a$ pour les puts OTM et $h=b$ pour les calls OTM. Les dérivées de $b$ et $a$ ont les signes de $p-2Tp'=1/2+(1-2H)d r^H$ et de $(1-p)+2Tp'=1/2-(1-2H)d r^H$. Les deux sont strictement positives pour $0<H\leq1/2$. Les valeurs temps croissent donc à tout strike normalisé. La convexité en strike et la parité suivent de la loi positive de moyenne un.

**Raccord aux prix existants.** Les deux branches terminales dominent la petite loi à $t_0$ en ordre convexe. En effet $m_0\leq0,1$, donc $p,1-p\geq1/4$ et le support à $t_0$ reste à distance au plus $8m_0$ du forward. Sur ce support la valeur temps de chaque branche terminale est au moins $c_i-|x-1|\geq 2m_0$ par la borne de Lipschitz des calls et puts. Celle de la petite loi reste au plus $m_0$. En dehors du support cette dernière vaut zéro.

Pour $t_0<T<T_1$, la branche affine mélange les deux lois de $t_0$ et du premier terme affine avec poids $1-\lambda,\lambda$. Dans la branche auxiliaire on interpole les quantiles $Q_\lambda=(1-\lambda)Q_0+\lambda Q_G$. Les intégrales de queue des quantiles croissent avec $\lambda$ à moyenne constante, ce qui donne l’ordre convexe. Pour $\lambda<1$, la composante $Q_0$ strictement croissante évite l’atome à la monnaie dans cette branche. La composante affine est continue au forward sous le noyau non dégénéré de ces calibrages. Le call ATM complet est strictement croissant en $\lambda$ car la branche affine a un poids positif et $c_A>m_0$. Le programme résout cette équation monotone pour que sa prime vaille $c_1\sqrt{T/T_1}$. Cela assure aussi la continuité du niveau ATM au raccord, sans creux mécanique créé par une interpolation en temps calendaire. [Ordre convexe et quantiles intégrés, théorème 5](https://www.vmsta.org/journal/VMSTA/article/99/read)

Au premier terme, on retrouve la grille ajustée et la loi affine complète. Sous les maturités cotées, ce raccord est une spécification de prix de vanilles normalisés. Il n’attribue aucune trajectoire particulière aux facteurs cachés. Aux nœuds cotés, une grille linéaire par morceaux peut toujours avoir des dérivées unilatérales distinctes. Avant le raccord, le code élimine les masses négatives de l’ordre de la tolérance du solveur par enveloppe convexe rationnelle, restaure l’ordre calendaire et contrôle exactement la masse totale et le premier moment avant conversion en flottants.

**Témoin numérique.** Le 24 novembre en séance de jour, $t_0=814,75$ secondes. Pour $H=0,25$ le coefficient vaut $-0,11468912$. En réinversant indépendamment les prix de puts et de calls à $0,199$ seconde, on obtient $T^{1/4}S(T)=-0,11468641$. Le même programme évalue aussi $H=0,5$. Les prix des deux extrapolations coïncident sur chaque contrat coté pour toute échéance $T\ge T_1$. L’expérience démontre à la fois la limite du modèle choisi et l’impossibilité de sélectionner l’exposant sur ces seuls panels.

## 5. Ce que disent les vanilles sur les deux vitesses

Pour chacune des vitesses 104,8 et 120 par an, les autres paramètres précédemment actifs sont ajustés sur les prix affines d’apprentissage du modèle de référence. Un premier programme linéaire minimise la plus grande différence de prix hybrides avec cette référence, mesurée en demi-fourchettes individuelles. Un second choisit, parmi les solutions à la tolérance numérique près, la grille la plus proche en somme des écarts absolus. Les contraintes sont la convexité des calls, la positivité des valeurs temps, les bornes aux extrémités et l’ordre calendaire. Le test ne participe à aucun de ces choix. Les prix comparés sont ceux des deux témoins après nettoyage numérique. La borne de 120 du calibrage historique n’intervient pas dans l’inversion des mesures de variance.

| 24 novembre 2026, séance de jour | Apprentissage | Test réservé |
|---|---:|---:|
| Options | 134 | 42 |
| Plus grand écart entre témoins, en demi-fourchettes | 0,0211 | 0,3756 |
| Options où les deux prix sont dans le carnet effectivement observé | 98 | 25 |
| RMSE en points, vitesse 104,8 | 35,59 | 77,57 |
| RMSE en points, vitesse 120 | 35,65 | 78,66 |

Les deux demi-vies sont 2,414 et 2,108 jours. Leur différence est voisine de 7 h 20. L’écart entre les deux prédictions reste inférieur à une demi-fourchette sur les 176 contrats. Les colonnes « dans le carnet » mesurent séparément l’accord avec les prix réels. Ces deux témoins ne constituent pas les bornes d’un intervalle d’identification exhaustif et ces cotations peuvent être asynchrones.

## Mesure supplémentaire qui identifie la persistance sous hypothèses

Les entrées supplémentaires sont quatre cotations synchrones de variation quadratique forward du log-indice, en variance annualisée décimale, sur quatre fenêtres adjacentes de même durée partant du calibrage. Les cours doivent utiliser le même sous-jacent et la même mesure de valorisation, avec suivi continu et sans exposition aux annonces du calendrier fourni. Le fichier d’exemple est simulé et porte la mention `kind: synthetic`. Pour une observation de marché, mettre l’origine vérifiable dans `source` et déclarer explicitement son indépendance. Le logiciel vérifie dates, sous-jacent, conventions et fourchettes. Le déclarant reste responsable de la provenance. Le VIX taiwanais est calculé à partir des prix d’options TAIEX et vise 30 jours. [Description officielle de TAIFEX](https://www.taifex.com.tw/enl/eng9/tradersQAProducts)

**Équation de mesure.** On suppose que les cotations de variance mesurent le noyau affine, sous portage déterministe. Le raccord marginal des prix de vanilles ne détermine pas à lui seul la variation quadratique d’une trajectoire. Une application aux swaps effectivement négociés demanderait de vérifier le lien économique, l’échantillonnage du contrat et la valorisation des sauts. Les résultats qui suivent sont conditionnels à cette hypothèse et à la vitesse lente connue. Les cotations d’options et les futures fournis dans l’archive n’apportent aucune cote de ce type.

Soit $h$ la durée de chaque fenêtre en années, $r=e^{-\kappa_s h}$, $q=e^{-\kappa_f h}$, avec $0<q<r<1$. Pour le noyau du projet,

$$z_j=B+A_s r^j+A_f q^j,\qquad j=0,1,2,3.$$

En effet $A_s=(v_s-\theta_s)(1-r)/(\kappa_s h)$ et $A_f=(1+2\ell/\eta^2)(v_f-\theta_f)(1-q)/(\kappa_f h)$. Le facteur $2/\eta^2$ est le second moment d’un saut exponentiel négatif. L’ordonnée $B=\theta_s+(1+2\ell/\eta^2)\theta_f+C\Gamma(2-Y)G^{Y-2}$ inclut la variation quadratique des petits sauts compensés. Une variance réalisée historique relèverait d’une autre mesure et d’une autre fenêtre d’observation.

**Identification avec prix exacts.** Pour $D_j=z_{j+2}-(1+r)z_{j+1}+rz_j$, on a $D_j=A_f(q-1)(q-r)q^j$. Ainsi $q=D_1/D_0$ si $D_0\ne0$ et si le rapport appartient à $(0,r)$. Si $D_0=D_1=0$, toutes les vitesses du facteur sans amplitude sont compatibles avec ces quatre nombres. Si $D_0=0$ mais $D_1\ne0$, le modèle de mesure est réfuté.

**Identification avec bid et ask.** À $q$ fixé, le vecteur
$$c(q)=(-rq,\; r+(1+r)q,\; -(1+r+q),\;1)$$
engendre l’orthogonal des trois colonnes indépendantes $1,r^j,q^j$. Il existe des amplitudes réelles compatibles avec les quatre fourchettes exactement si $\min_z c(q)z\le0\le\max_z c(q)z$ sur leur boîte. Les signes des quatre coefficients sont fixes. Les extrema sont donc obtenus sur deux sommets et sont affines en $q$. L’intersection des deux demi-droites avec $(0,r)$ donne l’ensemble entier, qui peut être vide, illimité en vitesse, ou réduit à un point. La demi-vie est $\log(2)/\kappa_f$ années. Les fourchettes donnent un ensemble de compatibilité déterministe, sans niveau de confiance statistique.

L’arithmétique des inégalités est rationnelle pour les fourchettes et le multiplicateur lent enregistré à 55 chiffres. Les vitesses et demi-vies affichées sont arrondies en flottants. L’intervalle est exact pour les trois amplitudes réelles libres, conditionnel au multiplicateur enregistré. Il est une borne extérieure pour un noyau avec contraintes de positivité et autres limites économiques. Avec des observations fournies, le programme cherche aussi un jeu de paramètres physique positif, vérifie les quatre prix obtenus puis réajuste la surface sur les strikes d’apprentissage. Une recherche infructueuse de ce témoin ne prouve pas l’absence de tout noyau physique. Un représentant ponctuel est exporté uniquement avec un témoin et son intervalle.

**Choix des fenêtres.** Pour la courbe pilote $z$ d’une vitesse et l’autre vitesse $q'$, la distance minimale en norme maximale à l’hyperplan concurrent est $|c(q')z|/\|c(q')\|_1$ par dualité des normes, atteinte en déplaçant les quatre coordonnées suivant les signes de $c$. Pour des cotations de demi-largeur uniforme $e$ dont chaque milieu peut s’éloigner de la vérité de $e$, $2e$ inférieur à cette distance exclut l’autre vitesse. On maximise le pire des deux seuils directionnels parmi des durées de 0,25 à 7 jours par pas de 0,25, entièrement hors annonce selon le calendrier du projet. Sur le pilote du 24 novembre, le maximum est atteint à 3,25 jours par fenêtre, avec un seuil strict de 0,00065076 en variance annualisée. Le seuil dépend des amplitudes du pilote.

| Test simulé sur quatre fenêtres de 3,25 jours | Demi-largeur de chaque cotation | Ensemble de vitesses compatibles, par an |
|---|---:|---:|
| Vérité 104,8 | 0,0001 | [103,67 ; 105,94] |
| Vérité 120 | 0,0001 | [118,87 ; 121,13] |
| Vérité 104,8 | 0,01 | [6,01 ; 277,48] |

Pour rejouer la première expérience avec réajustement du modèle, ou fournir quatre cotations réelles de même convention, utiliser le format de l’exemple. Le premier passage ci-dessus écrit `calibrage_reduit\results.json`. Avec `--fit` fourni au premier passage, donner le même fichier au second.

```powershell
py -3.12 .\Lancer.py limites --backend cuda --arch 86 --snapshot .\data\20261124.csv.gz --fit .\runs\limites_20261124\calibrage_reduit\results.json --variances .\examples\variances_simulees.json --out .\runs\limites_mesure
py -3.12 .\Verifier_limites.py .\runs\limites_mesure
```

Le scénario simulé à 104,8 donne un représentant à 104,8025/an dont les quatre valeurs sont dans leurs fourchettes. Après réajustement, sa RMSE en prix sur les 42 options réservées est de 83,45 points. Le modèle sur vanilles seules reste consultable sous `EtenduLimite` et le scénario sous `EtenduVarianceSimulee`. Avec des cotations déclarées de marché, le second modèle s’appelle `EtenduVarianceConditionnelle`. La commande `price --model` permet de choisir entre eux.

## Fichiers et vérification

`diagnostic_limites.json` contient la limite, sa vérification par inversion de Black, les différences de prix entre exposants, les écarts de prix entre vitesses et le calcul des fenêtres. `temoins_vanilles.json` permet de revaloriser chaque témoin sur le panel observé. `Verifier_limites.py` recalcule les RMSE par échéance et les pentes sur les strikes réservés à partir des CSV. Il contrôle l’ensemble en $q$ sur tous les sommets de la boîte de cotations et sur chaque segment entre leurs racines. Les tests automatisés exercent aussi la parité, les raccords, le calendrier, les deux signes du skew, le facteur rapide sans amplitude et une comparaison avec un solveur de programmation linéaire indépendant.

Depuis le dossier extrait, la commande suivante régénère l’archive à l’identique dans un fichier de sortie neuf.

```powershell
py -3.12 .\Generer_archive.py --out ..\HestonImproveSmileVolatility-source.zip
```
