# What TXO vanillas reveal about the two half-lives

The November 24, 2026 session provides 42 held-out options. The bid and ask prices and the keys used to hold out strikes are those of the previous distribution. The two fast mean-reversion speeds are 104.8 and 120 per year, corresponding to half-lives of 2.414 and 2.108 days. In this report an individual option distinguishes the two predictions if exactly one price lies between its bid and ask, endpoints included.

## Results for the 42 options

| Comparison | Both inside | Only 104.8 inside | Only 120 inside | Both outside | RMSE for 104.8 and 120, in points |
|---|---:|---:|---:|---:|---:|
| Previously distributed example fits | 25 | 0 | 0 | 17 | 77.57 and 78.66 |
| Refitted profiles, common surface adjustment | 34 | 0 | 0 | 8 | 78.55 and 79.55 |
| Refitted profiles, prices of four baskets preserved | 30 | 0 | 0 | 12 | 82.14 and 82.68 |
| Remaining parameters fixed at the same levels for both speeds | 33 | 0 | 3 | 6 | 81.20 and 77.16 |

Of the 25 contracts that originally had both predictions inside their spread, 24 still did after the common adjustment. The remaining contract had both outside. Ten of the 17 contracts that both models originally missed then had both prices inside. With the basket constraint, 22 of the original 25 retained both prices inside and three had both outside. The three exclusive outcomes in the last row depend on fixing the other parameters.

The basket constraint allows a ranking over the full panel. The difference in weighted squared loss, computed as loss at 104.8 minus loss at 120, lies in **[0.008046801, 0.152412751]** for every price vector that respects the bid–ask spreads and call-price shape constraints at each expiry. All 42 observations enter the score. It gives greater weight to errors that are large relative to the spread. RMSE in index points and the weighted score therefore answer different questions. With a common adjustment and no basket constraint, the bounds become **[−0.029926454, 0.106248242]**. The certificates provide two admissible price vectors that give opposite rankings.

This preference is conditional on the two calibrations and the vanilla portfolios whose prices the adjustment preserves. On November 15, 2024, with 40 different held-out options and a new calibration, the basket variant’s interval contained zero. Both rankings were possible. Earlier project studies used both historical panels. The basket variant was an exploratory check added after examining the primary comparison.

## Run and verify

The project includes the two raw snapshots, results ready for verification and the table of 42 options from November 24. The original distribution also included an upgrade patch for `Heston_Limites_Persistance.zip`. From the extracted project directory, the first checks use only the Python standard library.

```powershell
py -3.12 .\Verifier_vanilles.py .\reference_vanilles\20261124
py -3.12 .\Verifier_vanilles.py .\reference_vanilles\20241115
```

To recalibrate with CuPy on CUDA, choose a new output directory. The launcher uses pip and 64-bit Python 3.12. CPU mode evaluates the same equations with NumPy.

```powershell
py -3.12 .\Lancer.py discriminer --backend cuda --arch 86 --snapshot .\data\20261124.csv.gz --out .\runs\demi_vies
py -3.12 .\Verifier_vanilles.py .\runs\demi_vies
```

The verifier’s `--repricer` option recalculates all four models and the two example fits constructed to have close prices, using NumPy. Use the Python interpreter path printed by the launcher. For a dedicated environment named `.venv-heston-py312`, run

```powershell
.\.venv-heston-py312\Scripts\python.exe .\Verifier_vanilles.py .\runs\demi_vies --repricer
```

To price a file of contracts using the selected conditional fit at 120 per year, use the following model name. The earlier `limites` command remains available for the calibration focused on skew.

```powershell
py -3.12 .\Lancer.py price --backend cuda --arch 86 --fit .\runs\demi_vies\results.json --model VanillesPaniers_120 --contracts .\examples\limite_courte.csv --out .\runs\prix_paniers
py -3.12 .\Generer_archive.py --out ..\HestonImproveSmileVolatility-source.zip
```

## Training and selection

1. The original hash holds out series–strike pairs before prices are used. The same split applies to calls and puts and to both trading sessions. The 42 test contracts are priced using their original forwards. The verifier checks their spreads in the raw CSV and confirms that the contracts match the previous distribution’s manifest.
2. The model fits the 13:45 Taipei quotes and those of the preceding overnight session at 05:00. The current slow and fast variances are session-specific. The slow factor’s volatility of variance, its correlation and the jump intensity are shared. The slow speed is 1.4 per year. The reduced core switches off the small Lévy jumps. The long-run levels and other conventions are identical under both speed hypotheses.
3. In the training set, in-the-money (ITM) quotes are converted by put–call parity when at least three pairs support the forward. An allowance based on the dispersion of training parity forwards accounts for forward uncertainty. Overlapping intervals are intersected. If intervals conflict, the program retains the direct OTM quote and counts the conflict. It keeps at most one observation per session, series and strike. November 24 provided 140 regular-session observations, including six additional strikes, and 79 overnight observations. TAIFEX publishes the best bid and ask for the session. The distributed data omit individual row timestamps. [Official data and attribution](../data/ATTRIBUTION.md)
4. An initial optimization at the geometric mean of the two speeds gives price sensitivities to the speed and the nuisance parameters. Within each session and expiry, weights can range from half to twice their initial values, at fixed total weight. The procedure locally maximizes the information remaining after projecting out sensitivities to the other parameters. On the final training set the criterion rose from 0.02305 to 0.04265. This 85% increase measures local sensitivity of the core under the model assumptions. The table for the 42 contracts reports the discrimination achieved on observed quotes. [Atkinson and Fedorov on discrimination designs](https://doi.org/10.1093/biomet/62.1.57)
5. Three inner folds re-estimate the forwards, both cores and their marginal adjustment with the same degrees of freedom and three starting points per speed. Two weighting schemes and three affine weights (0.35, 0.65 and 0.90) are compared. Among candidates within 5% of the lowest mean robust loss, selection maximizes the excess of exclusive outcomes favoring the speed selected in those folds. The choice can be reproduced from `validation_interne.csv`. The folds favored 120 per year, an affine weight of 0.35 and the optimized weighting scheme. Each primary prediction is saved before comparison with its held-out quote.
6. The common adjustment is a mean-one discrete marginal distribution fitted subject to convexity and calendar ordering. It adjusts the two profiles symmetrically. A separate check allows each speed to use a different grid. The basket variant also requires the core and the hybrid surface to give the same prices for the portfolios listed in the report.

The primary selection gave mean distances to the bid–ask interval of **3.10 and 2.73 points**, compared with **4.34 and 3.99 points** for the earlier example fits. The discrimination calibrations involve trade-offs. At one day, the absolute skew error of `VanillesPaniers_120` was **0.410**, compared with **0.141** for `EtenduLimite`. Below the first expiry, the discrimination models retain the asymptotic construction with exponent 0.25. Each model’s own training slope determines its amplitude.

## Baskets and exact certificate

For each expiry with at least four training strikes spanning both sides of the forward, use the available OTM options in the band $|\log(K/F)|\leq0.10$. Positive weights are proportional to $\Delta K/K^2$, with trapezoidal quadrature at the boundaries, and normalized to sum to one. Weighted sums of bids and asks bound each finite portfolio of vanilla options. The four November baskets contain 84, 8, 5 and 17 strikes for the November 25, November 27, December 2 and December 16 expiries, respectively. The calculation uses vanilla prices alone and requires no variance swap quote. Both cores price all four training baskets within their bounds. The constraint specifies which basket prices the smile adjustment must preserve. [Strike weighting of premiums in the Cboe methodology](https://cdn.cboe.com/resources/vix/VIX_Methodology.pdf)

For forecasts $P_{104,i}$ and $P_{120,i}$, the difference in scores for a latent price vector $z$ is

$$D(z)=\sum_i w_i\frac{(P_{104,i}-z_i)^2-(P_{120,i}-z_i)^2}{s_i^2}.$$

A positive value favors 120 per year. The protocol uses $s_i=\max((ask_i-bid_i)/2,\text{tick}_i,10^{-4}F_i)$. For $n_g$ held-out contracts at expiry $g$, each contract has weight $w_i=\min(8,n_g)/(n_g\sum_h\min(8,n_h))$. For another session, the export orients the difference as the rival’s loss minus the loss of the speed selected in training. $D$ is affine in $z$. On the bid–ask box alone, its extrema occur at vertices. With the four baskets, the resulting test interval is [−0.001202, 0.156025]. The shape constraints are essential to establish a positive score on the November 24 panel.

Put prices are converted to call prices by parity using the protocol’s forwards and discount factors. Each expiry imposes price bounds, decreasing calls, admissible vertical spreads and call convexity, including the zero-strike call. These constraints apply to the grid of observed strikes. They assume neither synchronized quote timestamps nor statistical independence between strikes. Interpreting the prices as simultaneous values is conditional on the end-of-session quotes and the forwards used.

For the certificate, let $x$ be the normalized call-price vector, $l\leq x\leq u$ its bounds, $Ax\leq b$ the shape constraints and $D(x)=c_0+c^\top x$. For any multipliers $\lambda\geq0$, set $r=c+A^\top\lambda$. A lower bound is

$$c_0-\lambda^\top b+\sum_i\min(r_i l_i,r_i u_i).$$

Applying the same formula to $-D$ bounds the maximum. The verifier uses exact fractions for recorded decimal prices and parameters, rational multipliers and constraints. It checks two feasible rational vectors, then rounds the bounds outward. This deterministic interval describes the sensitivity of the ranking within the spreads. It has no frequentist interpretation.

## How much ambiguity can the surfaces absorb?

For each speed, hold the fitted physical parameters fixed and allow its 275 grid values to vary subject to the shape constraints. The training loss is the weighted average distance to the bid–ask intervals scaled by $s_i$. Its minima are 0.02831 and 0.02897. The two example fits in this section allow a margin of **0.05** above the higher minimum. Their achieved losses are 0.03876 and 0.03881. This budget is an explicit sensitivity assumption.

Minimizing the distance between models on **505 hypothetical strike–expiry combinations specified without using test quotes** yields two consistent sets of marginal distributions. On the **42 actual contracts**, their prices differ by at most **0.00720 index point**, or **0.02855 half-spreads** at most. For each contract considered separately, 41 of the 42 observed spreads even admit a price common to both envelopes at this budget. The grid choices attaining that price can differ across contracts. The pair of fits constructed on 505 nodes separately establishes simultaneous closeness on all 42.

Full results for both sessions are in `reference_vanilles`. The standalone `TXO_42_options_demi_vies.csv` uses UTF-8, semicolon delimiters and decimal commas. It records the bid, ask, both speeds’ prices and the contract-level classifications for the earlier comparison and both new specifications.
