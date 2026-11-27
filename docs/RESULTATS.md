# TXO option pricing results

**`EtenduEcheances` outperformed standard Heston at all four tested expiries in each of the two regular TXO sessions.** The comparison uses the `market` calibration objective and measures RMSE against bid–ask midpoints on the same held-out strikes, using the same forwards. [Paired results by session and expiry](../reference/rmse_par_contrat.csv)

## Regular session on November 24, 2026

On the 42 held-out options, the model selected on the inner folds achieved an overall RMSE of **78.51 index points**, compared with **114.29** for Heston and **81.48** for the previous regularized model. The reduction relative to Heston was **35.78 points (31.30%)**.

| Expiry | Test options | Heston | Previous full model | Full model with factor clocks | Selected model | Reduction relative to Heston |
|---|---:|---:|---:|---:|---:|---:|
| 2026-11-25 | 17 | 36.12 | 23.82 | 21.24 | 18.58 | 48.6% |
| 2026-11-27 | 5 | 44.80 | 63.81 | 35.30 | 30.28 | 32.4% |
| 2026-12-16 | 16 | 93.86 | 74.39 | 82.79 | 74.19 | 21.0% |
| 2027-01-20 | 4 | 306.35 | 200.18 | 186.67 | 200.22 | 34.6% |

The factor-clock model retains affine dynamics and achieved **79.12 points**, beating Heston at all four expiries. The model selected by inner validation combines the full affine model with a convex option-price grid. Its mean absolute error was 36.87 points. It placed 32 of 42 prices inside the spread, compared with 22 for Heston. The November 25 and December 16 expiries accounted for 33 of the 42 contracts. The November 27 and January 20 expiries had only five and four observations, respectively.

## Effect of settlement prices and model selection

| Model | Overall RMSE | November 27 RMSE | Expiries with lower RMSE than baseline Heston |
|---|---:|---:|---:|
| Baseline Heston | 114.29 | 44.80 | baseline |
| Heston with the same settlements | 122.07 | 53.84 | 2/4 |
| Previous regularized full model | 81.48 | 63.81 | 3/4 |
| New selection using quotes alone | 78.67 | 65.95 | 3/4 |
| Full two-clock model | 79.12 | 35.30 | 4/4 |
| Selected model | 78.51 | 30.28 | 4/4 |

The selected model used **164 official settlements** at training strikes. Each settlement lay within the strike range covered by the quotes in its training fold. January had only one quoted training strike, too few to define a range. The settlement weight was 4 and the projection penalty was 0.3. Removing settlements from both estimation and selection gave an overall RMSE of 78.67 points, but raised RMSE at the November 27 expiry to 65.95 points. Settlements therefore contributed to the result at this thinly traded expiry. The exchange’s internal method for determining them was unobserved.

The 134 training quotes and the outer split came from the previous version. The three call–put pairs needed to estimate the November 27 forward remained available in each inner fold. Seven of the eight eligible training strikes for that series thus contributed validation residuals. The rule selected one variant for the entire date. The contract-level files allow the comparisons to be checked. [Paired RMSEs](../reference/comparaison_rmse.json) · [Selection by fold](../reference/market/2026-11-24/calibrage_echeances.json)

## Scope and additional checks

Development drew on earlier November 24 results. In the first experiment, all parameters had been frozen before pricing the test contracts. It gave 32.45 points for November 27 and 503.15 for January 20. That result motivated restricting settlements to the training-strike range. The second version re-estimated the penalties, parameters and choice of model family using only the training folds. The **four wins on November 24** are an exploratory comparison on a previously examined session. [Initial experiment](../reference/premier_essai.json) · [Frozen parameters and surfaces](../reference/market/selection_echeances.json)

The **November 24 overnight check** used different quotes from the same day after the method had been fixed. Calibration used 79 quotes and testing used the other 24. At 05:00 Taipei time, the upcoming regular session’s settlements were excluded. The method selected the factor clocks and achieved **9.26 points against Heston’s 15.49**. The two eligible expiries had 23 test contracts and one test contract, respectively. This check complements the regular-session experiment. Validation on a later date remains open. [Overnight contracts and results](../reference/night/results.json)

In the regular session on **November 15, 2024**, overall RMSE on the 40 held-out options fell from **35.16 points** for Heston to **26.17** for `EtenduEcheances`, a **25.57%** reduction. One of the four expiries had a single test contract. This session was already part of the project dataset.

## Other objectives and transfer across dates

With calibration directly on squared price errors in points, the earlier regularized model achieved 78.04 points against 88.26 for Heston on the 2026 panel. The two-factor diffusion calibrated in points achieved 65.94. These fits use a different objective from the expiry-by-expiry comparison above. The 2024-to-2026 structural transfer experiments cover Heston, DeuxFacteurs, Etendu and EtenduReg. Each surface in the new procedure is estimated on the training data from its own session. [Calibration in points](../reference/points/metrics.csv) · [Spread-based calibration and transfer](../reference/market/metrics.csv)

## Numerical checks

An independent calculation compared 40 prices with the reference tables. It integrated the Riccati equations with DOP853, used a second Fourier inversion and, for the convex grid, priced the payoff using the probabilities recovered from differences in slope. The largest discrepancy was below 5.1 × 10⁻⁸ index point. The published grids passed the price-bound, convexity and vertical-spread checks. The masking test replaced the bid, ask, volume and settlement at every outer test strike and checked all training inputs. [Price checks](../reference/validation_prix_ode.json) · [Data and license](../data/ATTRIBUTION.md) · [Model](MODELE.md)
