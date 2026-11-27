# Contract-level recalibration on TXO

The two fast mean-reversion speeds are 104.8 per year (A, a half-life of 2.4141 calendar days) and 120 per year (B, 2.1083 days). **Calibration B outperformed standard Heston on overall held-out pricing RMSE in both regular sessions.** On November 15, 2024, B achieved 26.56 index points against Heston’s 35.16 and had lower RMSE at all four expiries. On November 24, 2026, B achieved 78.49 against 114.29 and had lower RMSE at three of the four expiries. [Paired results by expiry](../reference/rmse_par_contrat.csv)

On November 24, 2026, only B fell inside the held-out spread on two of the 42 contracts. In both cases, another admissible calibration removed that exclusivity.

| Contract expiring December 16, 2026 | Bid | Ask | Price A | Price B | Net margin | Target margin | Same outcome after omitting one validation fold |
|---|---:|---:|---:|---:|---:|---:|---:|
| 37,000 put | 530 | 535 | 545.5793 | 534.7388 | 0.2612 | 0.50 | 1 of 3 |
| 49,200 call | 107 | 135 | 135.3261 | 133.9468 | 0.3261 | 0.25 | 3 of 3 |

The net margin is the smaller of two distances, measured from the inside price to the nearer edge and from the outside price to the interval. A raw exclusive outcome requires exactly one prediction inside the closed bid–ask interval. The validation thresholds apply to predicted prices. The bids and asks come from the original records.

| November 24 calibration | Both inside | Only A | Only B | Neither | Midpoint RMSE for A, points | Midpoint RMSE for B, points |
|---|---:|---:|---:|---:|---:|---:|
| Original example fits that gave the count of 25 | 25 | 0 | 0 | 17 | — | — |
| Profiled cores and common adjustment, 35% core weight | 34 | 0 | 0 | 8 | 78.55 | 79.55 |
| Weights shared across contracts and selected by inner validation | 33 | 0 | 3 | 6 | 81.20 | 77.16 |
| **Local recalibration** | **33** | **0** | **2** | **7** | **79.66** | **78.49** |

Of the 25 contracts that initially admitted both prices, 23 still admitted both. The 49,200 call admitted only B. Both prices exceeded the ask on the November 27 call at 44,000. The 37,000 put was among the 17 contracts where both initial estimates fell outside the spread. The global weights also put only B inside on the December 46,000 call. In that contract’s validation neighborhood, those weights raised the distance-to-spread loss by 9.77% for A and 7.50% for B, exceeding the local 5% cap.

## Preference over all admissible market prices

If the market price is unknown within a spread, the ranking of two predictions by distance switches at their midpoint. Other quotes at the same expiry can narrow a contract’s admissible price interval through price bounds, vertical spreads and call convexity. A rational dual certificate supports every bound used. A feasible rational price vector is supplied for each expiry. This joint interpretation assumes the quotes are compatible with a single surface. The daily file does not give the individual timestamps of the bids and asks.

For the selected prediction pair, one price was closer for every admissible market price on nine contracts, eight favoring B and one favoring A. When all continuous mixtures of the five variants within the loss budgets were allowed, the preference held on the six contracts below. The bounds over mixture weights are numerical. The final column compares the six archived prediction pairs for the session, including the original fits.

| Expiry | Option | Uniform preference over admissible weights | Agreement across the six archived pairs |
|---|---|---|---|
| 2026-11-27 | 44,000 call | B | No |
| 2026-12-16 | 32,000 put | A | No |
| 2026-12-16 | 37,000 put | B | No |
| 2026-12-16 | 41,400 call | B | Yes |
| 2026-12-16 | 41,500 call | B | Yes |
| 2027-01-20 | 50,000 call | B | No |

For the 41,500 call, the other strikes capped the compatible price at about 1,549 within a raw bid–ask interval of 1,380 to 1,790. B at 1,553.77 was therefore always closer than A at 1,561.52, even though both fell inside the raw spread. Both prices exceeded the 1,580 ask on the 41,400 call. For the 49,200 call, an admissible price very close to 135 could be closer to A even though A exceeded the ask.

A hindsight search then allowed each contract to choose any continuous mixture of admissible weights, with access to its target quote and with the cross-strike consistency constraint relaxed. Within this family, an exclusive outcome at the target margin was attainable for at most 3 of the 42 contracts, including only one of the original 25 that admitted both prices. The three contracts were the December 37,000 put and 49,200 call and the January 50,000 call. For every one of the 42 contracts, some admissible weights precluded an invariant exclusive outcome. The profiled core prices in the JSON provide explicit counterexamples for the two nominally exclusive outcomes.

On November 15, 2024, the same procedure placed both prices inside on 23 contracts, only B inside on one and both outside on 16, out of 40. For the December 18, 2024 call at 24,500, the two predictions were 71.6723 and 72.1000 against a bid of 72 and an ask of 80. Both sessions had already been studied in the project. The evaluation is retrospective.

## Weight selection and sensitivity

1. The historical split holds out strikes by series, jointly for calls, puts and both the regular and overnight sessions. Parity forwards, the core and the adjustments are estimated on eligible training strikes. The November 24 final training set contained 140 regular-session options and 79 options from the preceding overnight session. The three inner folds produced 133 out-of-fold regular-session predictions. Before predictions are frozen, target contracts enter through their eligibility under the original rule and through their strike and maturity.
2. Each speed has five base fits. The first two use a core whose nuisance parameters are re-estimated at that speed, with and without the common adjustment. The next two use the parameters of the pilot fitted at the geometric mean of the speeds, with and without the adjustment. The fifth refits the core while holding the sum of the slow and fast instantaneous variances in each session at the pilot’s value. The common adjustment assigns 35% to the core and 65% to the auxiliary marginal distribution.
3. For each contract, validation options receive weights based on proximity in log maturity (bandwidth of one doubling) and log-moneyness standardized by 0.35 times the square root of time to expiry (bandwidth of 0.75 standardized units). The Gaussian kernel receives 90% of the weight and the original expiry weighting receives 10%. The same five mixture weights apply to both speed hypotheses for that contract. The procedure enumerates all 1,001 combinations on a grid with step 0.1. It maximizes the local weighted frequency of validation options for which exactly one price lies inside by the required margin, whichever speed that favors. The target margin is the smaller of one tenth of the full spread and one quarter of the tick applicable at the midpoint.
4. For each speed, the absolute midpoint error and the distance to the spread, each divided by the contract’s price scale, are averaged over both the full validation set and the local neighborhood. Each cap is 105% of the corresponding profiled reference loss. Ties in frequency are broken using the sum of local losses. A linear program retains as much of each contract’s local weighting as possible, moving its weights toward the reference as needed to respect price bounds, vertical spreads and expiry-level convexity at all quoted strikes on both surfaces. The checks cover this finite grid.
5. Once predictions have been frozen, linear programs find the extreme prices over the full continuous weight simplex subject to the same caps. To test uniform preference, they also find extrema of the price difference and the midpoint of the predictions under weights shared by both speeds. The relaxation allows weights to vary by contract and omits the cross-strike consistency constraint, giving a conservative robustness test. Leaving out one validation fold at a time repeats weight selection and the cross-strike adjustment with the final base fits held fixed.

The procedure targets persistence. At the first maturity where a held-out slope could be estimated, absolute skew error moved from 0.4261 to 0.4482 for A and from 0.4272 to 0.4262 for B relative to the profiled reference. The `limites` command reproduces the separate study of skew as maturity tends to zero.

## Run on Windows

Extract the ZIP and open PowerShell in the directory containing `Lancer.py`. The launcher uses 64-bit Python 3.12 and pip wheels. CUDA mode uses the CuPy engine. The distributed results were recalculated with NumPy on CPU. Choose a new output directory for each recalibration.

```powershell
py -3.12 .\Lancer.py par-contrat --backend cuda --arch 86 --snapshot .\data\20261124.csv.gz --out .\runs\contrats_20261124
py -3.12 .\Verifier_contrats.py .\runs\contrats_20261124
```

For CPU mode, replace `--backend cuda --arch 86` with `--backend cpu`. For the other session, replace `20261124` with `20241115` in the snapshot and output names. Use `--vitesses 104.8 120` to specify the pair. The first price column corresponds to the lower speed.

The verifier below uses the standard library to read the TAIFEX files and check the strikes, frozen predictions and rational certificates. The `--recalculer` option also reprices the base fits, repeats the selection and solves the linear programs again. For that option, use the Python interpreter printed by the launcher.

```powershell
py -3.12 .\Verifier_contrats.py .\reference_contrats\20261124
.\.venv-heston-py312\Scripts\python.exe .\Verifier_contrats.py .\reference_contrats\20261124 --recalculer
py -3.12 .\Generer_archive.py --out ..\HestonImproveSmileVolatility-source.zip
```

## Output files

- `Contrats_TXO.csv` gives both predictions, bid, ask, outcomes and intervals for each option. It uses UTF-8 with a byte order mark, semicolon delimiters and decimal commas.
- `calibrage.json` contains the parameters of the base fits, convergence diagnostics and out-of-fold predictions.
- `previsions_gelees.json` records prices and weights before evaluation. `bilan.json` contains hashes, aggregate statistics and skew measures.
- `contrats.json` gives numerical bounds, leave-one-fold-out results and the other archived pairs available. `certificats_prix.json` supports verification of contract-level market price bounds in rational arithmetic.

Daily market data from the Taiwan Futures Exchange, Securities and Futures Bureau, Financial Supervisory Commission. The snapshots, license and hashes are included. [Official quotes](https://data.gov.tw/en/datasets/11320) · [Attribution and provenance](../data/ATTRIBUTION.md)
