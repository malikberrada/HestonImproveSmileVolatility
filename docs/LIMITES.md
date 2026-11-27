# The zero-maturity skew limit and persistence of the fast factor

The `limites` command extends the TXO surface below the first quoted expiry and measures what prices reveal about the fast mean-reversion speed. It fits the training strikes and evaluates the held-out strikes. Earlier versions of the project used these historical panels during development. The engine installs with pip on 64-bit Python 3.12 and uses NumPy on CPU or CuPy on CUDA 13.

## Replay on Windows

From the extracted directory, run the commands below to reproduce the reduced calibration from the supplied reference, fit the short-maturity extension, calculate two example fits with different persistence and write the results to a new directory.

```powershell
py -3.12 .\Lancer.py limites --backend cuda --arch 86 --snapshot .\data\20261124.csv.gz --out .\runs\limites_20261124
py -3.12 .\Verifier_limites.py .\runs\limites_20261124
```

Use `--backend cpu` to select NumPy. To reuse your own reduced calibration, add `--fit .\runs\skew_id\results.json`. The quote and calendar hashes and the session timestamp must match. The exported model is `EtenduLimite`. Calls and puts expiring before the first quoted maturity are priced at the exact calibration time. A scenario may be used if its exposure at the first maturity matches.

```powershell
py -3.12 .\Lancer.py price --backend cuda --arch 86 --fit .\runs\limites_20261124\results.json --contracts .\examples\limite_courte.csv --out .\runs\prix_courts
py -3.12 .\Lancer.py limites --backend cpu --snapshot .\data\20241115.csv.gz --out .\runs\limites_20241115
py -3.12 .\Lancer.py limites --backend cpu --base .\reference\night --snapshot .\data\20261124.csv.gz --out .\runs\limites_nuit
```

Pass `--exposant 0.5` to construct the finite-skew example. The default exponent is 0.25. The proof below gives the properties of both constructions. The `evidence_limites` directory contains diagnostics for all three sessions and the parameters of the two November 2026 example fits.

## Observations on TXO

| Session | Held-out options | New model RMSE (points) | Held-out strikes for the short-dated slope | Absolute slope error, EtenduEcheances | Absolute slope error, EtenduLimite |
|---|---:|---:|---:|---:|---:|
| November 24, 2026, regular, slope at 0.99 days | 42 | 78.6602 | 6 | 0.83769 | 0.14124 |
| November 15, 2024, regular, slope at 4.99 days | 40 | 26.5621 | 11 | 0.12991 | 0.02208 |
| November 24, 2026, overnight | 24 | 18.6507 | 0 eligible series | — | — |

The reduced model had already achieved the slope error reductions of 83.14% and 83.00%. Every one of the 442 prices across the three panels still rounds to the same hundredth of an index point as in that version. The largest numerical price adjustment was 0.000042 point. The overnight session supports price comparisons. It has no held-out expiry with at least four eligible strikes spanning both sides of the forward for a slope estimate. In the November 24 regular session, overall RMSEs for Heston, EtenduEcheances and EtenduLimite were 114.29, 78.51 and 78.66 points, respectively.

## 2. Skew below the first quoted maturity

Prices are normalized by the forward and the discount factor. Forward log-moneyness is $k=\log(K/F)$, time $T$ is in ACT/365 years and implied volatility is expressed as a decimal. At the observed expiries, the slope is the regression slope of implied volatility on $k$ for $|k|\leq 0.025$. The limit below concerns the pointwise derivative $S(T)=\partial_k\sigma_{\mathrm{imp}}(0,T)$.

**Construction.** At the first quoted maturity $T_1$, let $c_A,c_G$ be the normalized ATM call premiums of the affine core and auxiliary grid. With affine weight $w=0.35$, set $c_1=wc_A+(1-w)c_G$, $m_0=\min(c_A,c_G)/10$ and $t_0=T_1(m_0/c_1)^2$. Both premiums must be strictly positive. At every maturity $0<T\leq t_0$, set $r=T/t_0$ and

$$
m=m_0\sqrt r,\qquad p=(1-m)/2+d r^H,\qquad a=2m/(1-p),\quad b=2m/p .
$$

The normalized terminal law is uniform on $[1-a,1]$ with mass $1-p$ and uniform on $[1,1+b]$ with mass $p$. It is continuous, positive and has mean one because $(1-p)a/2=pb/2=m$. The ATM call is worth $m$ and the probability of finishing strictly above the forward is $p$. The amplitude $d$ uses the slope $s_1$ fitted to the first maturity’s training strikes. Take $-s_1 T_1^{1/2-H}t_0^H/\sqrt{2\pi}$, clipped to $[-0.20,\;0.20]$. If the expiry supplies no slope estimate, set $d=0$. This rule anchors the extrapolation amplitude to a slope observed over a band of strikes. The choice of $H$ remains an assumption.

**Proof of the limit.** Write $v=\sigma_{\mathrm{ATM}}\sqrt T$. Black’s ATM formula gives $m=2\Phi(v/2)-1$. At the money the derivative of the normalized call with respect to $k$ is $-p$. Implicit differentiation of Black’s formula gives

$$
S(T)=\frac{\Phi(-v/2)-p}{\sqrt T\,\phi(v/2)}
=-\frac{d (T/t_0)^H}{\sqrt T\,\phi(v/2)} .
$$

Since $m\to0$, we have $v\to0$. Hence

$$
\lim_{T\downarrow0}T^{1/2-H} S(T)=-\frac{\sqrt{2\pi}\,d}{t_0^H},\qquad
\lim_{T\downarrow0}\sigma_{\mathrm{ATM}}(T)=\frac{\sqrt{2\pi}\,m_0}{\sqrt{t_0}} .
$$

If $d\ne0$ and $H<1/2$, the slope diverges with the sign of $-d$. For $H=1/2$ it has a finite limit. If $d=0$, it is zero at every $T\leq t_0$. Here $H$ describes the extension of the marginal distributions. The construction makes no assumption about the path regularity of volatility. [Gerhold, Gülüm and Pinter on digital prices and implied volatility slopes](https://arxiv.org/abs/1310.3061)

**Convexity and calendar ordering.** Write $x=K/F$. The time value on either side is $m(1-|x-1|/h)_+^2$, where $h=a$ for OTM puts and $h=b$ for OTM calls. The derivatives of $b$ and $a$ have the signs of $p-2Tp'=1/2+(1-2H)d r^H$ and $(1-p)+2Tp'=1/2-(1-2H)d r^H$, respectively. Both are strictly positive for $0<H\leq1/2$. Time values therefore increase at every normalized strike. Strike convexity and put–call parity follow from the positive mean-one law.

**Joining the extension to existing prices.** Both terminal components dominate the short-maturity law at $t_0$ in convex order. Indeed $m_0\leq0.1$, hence $p,1-p\geq1/4$, and the support at $t_0$ stays within $8m_0$ of the forward. On this support the Lipschitz bound for calls and puts gives a time value of at least $c_i-|x-1|\geq 2m_0$ for each terminal component. The short-maturity law has time value at most $m_0$ on the support and zero outside it.

For $t_0<T<T_1$, the affine component mixes the law at $t_0$ and the first affine maturity’s law with weights $1-\lambda,\lambda$. The auxiliary component interpolates quantiles as $Q_\lambda=(1-\lambda)Q_0+\lambda Q_G$. The upper-tail integrals of the quantiles increase with $\lambda$ while the mean stays fixed, establishing convex order. For $\lambda<1$, the strictly increasing $Q_0$ component prevents an atom at the money in this component. The affine component is continuous at the forward for the nondegenerate cores in these calibrations. The full ATM call premium increases strictly with $\lambda$ because the affine weight is positive and $c_A>m_0$. The program solves this monotone equation so that the premium equals $c_1\sqrt{T/T_1}$. This also makes the ATM level continuous at the join and avoids a dip induced by interpolating in calendar time. [Convex order and integrated quantiles, Theorem 5](https://www.vmsta.org/journal/VMSTA/article/99/read)

At the first quoted maturity the construction recovers the fitted grid and the full affine law. Below the quoted maturities, the extension specifies normalized vanilla prices. It leaves the paths of the latent factors unspecified. At quoted nodes a piecewise linear grid can still have distinct one-sided derivatives. Before joining the components, the code uses a rational convex envelope to remove negative masses on the order of solver tolerance, restores calendar ordering and checks the total mass and first moment exactly before converting to floating point.

**Numerical example.** In the November 24 regular session, $t_0=814.75$ seconds. For $H=0.25$ the limiting coefficient is $-0.11468912$. Independent inversion of put and call prices at $0.199$ seconds gives $T^{1/4}S(T)=-0.11468641$. The same program also evaluates $H=0.5$. Both extrapolations give identical prices for every quoted contract at every maturity $T\ge T_1$. The experiment establishes the limit for the chosen model and shows why these panels alone cannot select the exponent.

## 5. What vanillas reveal about the two speeds

For each fast speed, 104.8 and 120 per year, the other previously active parameters are fitted to the reference model’s affine training prices. A first linear program minimizes the largest hybrid price difference from that reference in units of the individual half-spreads. A second program selects, among solutions within numerical tolerance, the grid closest in total absolute deviation. Constraints enforce call convexity, nonnegative time value, endpoint bounds and calendar ordering. All choices exclude test data. The comparison uses the two resulting fits after numerical cleanup. The upper bound of 120 in the historical calibration plays no role when inverting variance measurements.

| November 24, 2026, regular session | Training | Held-out test |
|---|---:|---:|
| Options | 134 | 42 |
| Largest difference between the two fits, in half-spreads | 0.0211 | 0.3756 |
| Options with both prices inside the observed spread | 98 | 25 |
| RMSE in points, speed 104.8 | 35.59 | 77.57 |
| RMSE in points, speed 120 | 35.65 | 78.66 |

The two half-lives are 2.414 and 2.108 days, about 7 hours and 20 minutes apart. The two predictions differ by less than half a spread on all 176 contracts. The counts of prices inside the spread measure agreement with actual quotes separately. These two example fits do not delimit the entire identified set, and the quotes may be asynchronous.

## An additional measurement that identifies persistence under stated assumptions

The additional inputs are four synchronous quotes on forward quadratic variation of the log index, in decimal annualized variance units, over four consecutive equal-length windows starting at calibration. They must use the same underlying and pricing measure, with continuous monitoring and no exposure to announcements on the supplied calendar. The example file is simulated and labeled `kind: synthetic`. For a market observation, give a verifiable origin in `source` and explicitly declare its independence. The software checks dates, underlying, conventions and spreads. The person supplying the data is responsible for provenance. Taiwan’s VIX is calculated from TAIEX option prices and targets a 30-day horizon. [TAIFEX description](https://www.taifex.com.tw/enl/eng9/tradersQAProducts)

**Measurement equation.** Assume that the variance quotes measure the affine core under deterministic carry. Extending the vanilla marginals alone does not determine the quadratic variation of an underlying path. Applying the method to traded swaps would require checking the economic link, contract sampling and treatment of jumps in pricing. The following results are conditional on this measurement assumption and a known slow speed. The supplied option and futures data contain no such variance quotes.

Let $h$ be each window’s length in years, $r=e^{-\kappa_s h}$ and $q=e^{-\kappa_f h}$, with $0<q<r<1$. For this project’s affine core,

$$z_j=B+A_s r^j+A_f q^j,\qquad j=0,1,2,3.$$

Indeed, $A_s=(v_s-\theta_s)(1-r)/(\kappa_s h)$ and $A_f=(1+2\ell/\eta^2)(v_f-\theta_f)(1-q)/(\kappa_f h)$. The factor $2/\eta^2$ is the second moment of a negative exponential jump. The intercept $B=\theta_s+(1+2\ell/\eta^2)\theta_f+C\Gamma(2-Y)G^{Y-2}$ includes the quadratic variation of compensated small jumps. Historical realized variance would correspond to a different measure and observation window.

**Identification with exact prices.** For $D_j=z_{j+2}-(1+r)z_{j+1}+rz_j$, we have $D_j=A_f(q-1)(q-r)q^j$. Thus $q=D_1/D_0$ if $D_0\ne0$ and the ratio lies in $(0,r)$. If $D_0=D_1=0$, every speed for the zero-amplitude factor is compatible with the four numbers. If $D_0=0$ but $D_1\ne0$, the measurement model is rejected.

**Identification with bid and ask prices.** At fixed $q$, the vector

$$c(q)=(-rq,\; r+(1+r)q,\; -(1+r+q),\;1)$$

spans the orthogonal complement of the three independent columns $1,r^j,q^j$. Real amplitudes compatible with all four spreads exist exactly when $\min_z c(q)z\le0\le\max_z c(q)z$ on the box defined by those spreads. The four coefficients have fixed signs. The extrema are therefore attained at two vertices and are affine in $q$. Intersecting the two half-lines with $(0,r)$ gives the entire compatible set. It may be empty, unbounded in speed or a single point. The half-life is $\log(2)/\kappa_f$ years. The quotes define a deterministic compatibility set with no statistical confidence level.

The inequalities are evaluated in rational arithmetic for the quoted bounds and the slow multiplier recorded to 55 digits. Displayed speeds and half-lives are rounded floating-point values. The interval is exact for three unrestricted real amplitudes, conditional on the recorded multiplier. It is an outer bound for a core subject to positivity and other economic restrictions. When observations are supplied, the program also searches for a positive physical parameter vector, checks that all four prices lie in their intervals and refits the surface to the training strikes. An unsuccessful search does not establish that every physical core is infeasible. The program exports a point estimate only alongside a feasible example and its interval.

**Window selection.** For the pilot curve $z$ at one speed and the competing multiplier $q'$, the minimum distance in the maximum norm to the competing hyperplane is $|c(q')z|/\|c(q')\|_1$ by norm duality. The minimum is attained by moving the four coordinates along the signs of $c$. For quotes of uniform half-width $e$ whose midpoint can differ from the true value by $e$, the competing speed is excluded when $2e$ is strictly below that distance. The program maximizes the smaller of the two directional thresholds over windows from 0.25 to 7 days in increments of 0.25 days, entirely outside announcement periods on the project calendar. For the November 24 pilot, the optimum is 3.25 days per window, with a strict half-width threshold of 0.00065076 in annualized variance. The threshold depends on the pilot amplitudes.

| Simulation with four 3.25-day windows | Half-width of each quote | Compatible speeds per year |
|---|---:|---:|
| True speed 104.8 | 0.0001 | [103.67, 105.94] |
| True speed 120 | 0.0001 | [118.87, 121.13] |
| True speed 104.8 | 0.01 | [6.01, 277.48] |

To replay the first simulation with a model refit, or to supply four real quotes under the same convention, use the example file format. The initial run above writes `calibrage_reduit\results.json`. If you supplied `--fit` on the first run, pass the same file on the second.

```powershell
py -3.12 .\Lancer.py limites --backend cuda --arch 86 --snapshot .\data\20261124.csv.gz --fit .\runs\limites_20261124\calibrage_reduit\results.json --variances .\examples\variances_simulees.json --out .\runs\limites_mesure
py -3.12 .\Verifier_limites.py .\runs\limites_mesure
```

The simulation at 104.8 gives a representative speed of 104.8025 per year whose four values lie inside their respective spreads. After refitting, its price RMSE on the 42 held-out options is 83.45 points. The vanilla-only model is available as `EtenduLimite` and the simulated scenario as `EtenduVarianceSimulee`. With inputs declared as market quotes, the second model is named `EtenduVarianceConditionnelle`. Use `price --model` to select one.

## Files and verification

`diagnostic_limites.json` contains the limit, its check by Black inversion, price differences between exponents and between speeds, and the window calculation. `temoins_vanilles.json` can be used to reprice each example fit on the observed panel. `Verifier_limites.py` recalculates RMSEs by expiry and held-out strike slopes from the CSVs. It checks the set in $q$ at every vertex of the quote box and on every segment between their roots. Automated tests also cover parity, the joins, calendar ordering, both skew signs, a fast factor with zero amplitude, and a comparison with an independent linear programming solver.

From the extracted directory, the following command regenerates the same archive in a new output file.

```powershell
py -3.12 .\Generer_archive.py --out ..\HestonImproveSmileVolatility-source.zip
```
