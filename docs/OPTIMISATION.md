# Short-dated skew and identification of the pricing model

`EtenduSkewReduit` is a variant of the Heston-regime engine for 64-bit Python 3.12. On the six held-out one-day TXO strikes on November 24, 2026, the absolute slope error fell from 0.838 to 0.141. Across the 42 test options that day, price RMSE rose from 78.51 to 78.66 points. The package includes the reference results, source code, engine wheel and both snapshots used in the study.

## Recalculate on Windows

From the extracted directory containing `Lancer.py`, run the following two PowerShell commands. The first uses the supplied `reference/market` calibration, rebuilds the panel from the snapshot and **re-estimates** the reduced affine core and the surface. The second recalculates RMSEs and slopes from contract-level prices and compares them with the reference values. The launcher installs dependencies from pip wheels. GPU calculations use CuPy and NVRTC and require a driver compatible with CUDA 13.0. [CuPy installation](https://docs.cupy.dev/en/stable/install.html)

```powershell
py -3.12 .\Lancer.py optimise --backend cuda --arch 86 --threads 10 --snapshot .\data\20261124.csv.gz --out .\runs\skew_id
py -3.12 .\Verifier_optimisation.py .\runs\skew_id
```

To reuse your own calibration, add `--base "F:\path\to\quatre_echeances"` to the first command. The directory must contain the results of `run --objective market`, the regularized core parameters, the input audit and the expiry-model selection. The program checks the input hashes and trading session. Each run writes to a new output directory.

To **also repeat the initial calibration and variant selection** from the raw quotes, run the commands below. The `table` comparison checks the earlier November 24 models. The verifier checks the new one.

```powershell
py -3.12 .\Lancer.py run --backend cuda --arch 86 --threads 10 --objective market --skew-id --compare-reference table --snapshot .\data\20261124.csv.gz --out .\runs\skew_id_complet
py -3.12 .\Verifier_optimisation.py .\runs\skew_id_complet
```

The other two checks use the same estimation rules.

```powershell
py -3.12 .\Lancer.py optimise --backend cuda --arch 86 --snapshot .\data\20241115.csv.gz --base .\reference\market --out .\runs\skew_id_2024
py -3.12 .\Lancer.py optimise --backend cuda --arch 86 --snapshot .\data\20261124.csv.gz --base .\reference\night --out .\runs\skew_id_nuit
```

To price other options on the calibration date, use the conventions in the example CSV.

```powershell
py -3.12 .\Lancer.py price --backend cuda --arch 86 --fit .\runs\skew_id\results.json --model EtenduSkewReduit --contracts .\examples\contrats.csv --out .\runs\prix_skew_id
```

For CPU execution, replace `--backend cuda --arch 86` with `--backend cpu`. This selects NumPy. The checks reported here ran on CPU under Linux.

## Results on held-out strikes

Skew is the regression slope of implied volatility against forward log-moneyness in the window $|\log(K/F)|\leq 0.025$. A unit slope corresponds to a change of about one volatility point per 1% change in forward log-moneyness. Test quotes were held out by strike before the forward estimates were constructed. Both dates had already been studied during development.

| Session and maturity | Held-out ATM strikes | Market | Heston | EtenduEcheances | EtenduSkewReduit | Reduction in absolute slope error relative to EtenduEcheances |
|---|---:|---:|---:|---:|---:|---:|
| November 24, 2026, about 1 day | 6 | −0.647 | −0.082 | −1.484 | −0.505 | 83.14% |
| November 15, 2024, about 5 days | 11 | −1.562 | −1.297 | −1.432 | −1.540 | 83.00% |

Across all 31 near-the-money strikes expiring November 25, combining training and test observations, the market slope was −0.384, the previous model’s was −1.578 and the new model’s was −0.504. Only four near-the-money training strikes were available for November 27, so the slope correction was disabled at that expiry. The overnight test had only one near-the-money strike at its first expiry. The held-out strikes therefore do not determine an independent overnight slope.

| Session | Test options | Heston | EtenduEcheances | EtenduSkewReduit | Prices inside the spread, previous → new |
|---|---:|---:|---:|---:|---:|
| November 24, 2026, regular | 42 | 114.29 | 78.51 | 78.66 | 32 → 25 |
| November 15, 2024, regular | 40 | 35.16 | 26.17 | 26.56 | 21 → 17 |
| November 24, 2026, overnight | 24 | 15.49 | 9.26 | 18.65 | 19 → 10 |

In the November 24 regular session, the reduced model’s RMSEs were 18.52, 30.24, 74.79 and 199.99 points in expiry order. It retained lower RMSE than Heston at all four expiries. The earlier selection used the factor-clock family overnight. The new variant fits a grid of marginal distributions on a reduced core in all three sessions. The overnight check shows the pricing cost of that choice.

## Parameter estimation

1. Start from the `EtenduReg` core fitted to training data. For each parameter normalized to its allowed range, calculate the price derivative for every training option. Divide each Jacobian row by the option’s price `scale` and by the square root of the number of observations. The scale is the maximum of the half-spread, the tick and 0.0001 times the forward.
2. Test whether small jumps can be removed by setting `C=0`. If the maximum change in training prices is at most 0.10 price-scale units, remove `C` and set the now inactive exponent to `Y=1.5`. This gives a parsimonious representation at that tolerance.
3. Pivoted QR selects named parameter coordinates. The smallest retained singular value must be at least the larger of 1 and 0.0001 times the largest singular value of the block under evaluation. Under the linear approximation, the threshold of 1 corresponds to a root-mean-square move of one price-scale unit for a unit displacement in normalized coordinates. Discarded coordinates take their model reference values. Re-estimate the others using the penalties previously selected on the training folds, then recalculate the rank at the new point. The pilot and penalties enter the calibration. Only training quote prices enter the rank calculation.
4. Profile the retained mean-reversion speeds on a grid, re-optimizing the other free coordinates using prices alone. Eight scenarios move quote midpoints within their spreads and re-estimate the full and reduced cores with the pilot and selection rules frozen. The profile ranges provide conditional numerical evidence.

On November 24, 2026, the full core had numerical rank **12/14** at the historical relative threshold and **7/14** at the threshold of one price-scale unit. The reduced calibration retained **6/6** at the latter threshold. The fitted coordinates were `v_s`, `xi_s`, `rho_s`, `v_f`, `kappa_f` and `ell`. The slow speed was fixed at 1.4 per year. The fast speed reached its upper bound of 120 per year. Fits at 104.80, 112.14 and 120 were all within 5% of the lowest profile loss explored.

The final price combines 35% affine price with 65% grid price. To measure confounding between the grid and the parameters, project the hybrid price Jacobian onto the orthogonal complement of the sensitivities to the interior grid nodes. At the one-price-scale threshold, the hybrid rank is **5/6 with the grid frozen**. It is **0/6 in the conservative diagnostic that allows the grid to offset parameter changes freely**, relaxing its shape constraints and penalties. The two diagnostics distinguish the core’s stability under the chosen conventions from the information vanilla prices provide about its economic parameters. Unique identification of the hybrid model’s parameters remains open.

## Slope estimation

For each maturity of at most seven days, select training strikes within 2.5% in log-moneyness for which both market and reference implied volatilities can be calculated. The fit requires eight distinct strikes, including at least two on each side of the forward. The market slope uses bid–ask midpoints. A leave-one-strike-out jackknife estimates its standard error. If $d$ is the difference between the market slope and the initial reduced surface slope and $s$ is the standard error, the target correction is $d\,d^2/(d^2+s^2)$.

The correction acts on nodes around the forward. A quadratic program penalizes changes in value and curvature and targets the implied volatility slope. It recomputes vegas and implied volatilities after every step. Constraints enforce nonnegative time value, strike convexity and calendar ordering of the discrete component. The initial grid penalty and settlement weight come from the inner training folds for the marginal family. Settlements at held-out strikes are excluded.

At the one-day expiry, the slope on the 25 training strikes was −0.246, with a jackknife standard error of 0.659. Treating the implied volatility intervals independently gave an outer slope range of −4.646 to +4.116. The midpoint estimate is therefore sensitive to the price convention. These observations are at finite quoted maturities. The limiting ATM derivative as maturity tends to zero is a separate question.

## Checks and files

The masking check removed bid, ask, volume and settlement from 1,560 raw rows at held-out strikes. On CPU it recovered the same 134 training quotes, 164 training settlements, parameters, grid and fitted slopes. An independent calculation repriced 25 held-out options across the three sessions by solving the Riccati equations, inverting the Fourier transform and integrating the payoff against the discrete grid probabilities. The largest discrepancy was below 0.000000001 index point.

| File | Contents |
|---|---|
| `Resultats_optimisation.csv` | Metrics by session, model, expiry and sample |
| `Temoins_optimisation.json` | Numerical reference values used by the verifier |
| `DATE/EtenduSkewReduit_prices.csv` in the output directory | Price, implied volatility, spread, strike and test indicator |
| `DATE/comparaison_skew.json` | RMSEs and slopes for training, test and full panels |
| `DATE/identification_skew.json` | Free and fixed parameters, singular values, profiles, hybrid rank and eight quote scenarios |
| `results.json` | Parameters and surface to pass to `price` |

The verifier requires matching contracts, quote midpoints, test RMSEs rounded to two decimal places, free parameters and ranks. It allows differences of up to 0.01 point per price and 0.001 for the slopes compared. Data attribution is in `data/ATTRIBUTION.md`.

From the extracted directory, this command rebuilds a standalone ZIP containing the code, pip wheel, snapshots and reference values. Choose a new output file.

```powershell
py -3.12 .\Generer_archive.py --out ..\HestonImproveSmileVolatility-source.zip
```
