# HestonRegime — TXO options with CuPy and NumPy

The `par-contrat` command recalibrates each half-life using observations near the target strike, checks the resulting prices against the TXO bid–ask spreads and measures their sensitivity to the calibration choice. [Results for the 42 contracts and PowerShell commands](PAR_CONTRAT.md)

The `discriminer` command compares two fast mean-reversion speeds on the same held-out options. It reports contract-level prices and two verifiable certificates based on TAIFEX spreads. [Results, assumptions and Windows commands](DISCRIMINATION.md)

The `limites` command extends the skew analysis to zero maturity and compares the fast speeds on the same quotes. The guide includes the proof, TXO results, an identification procedure using four variance intervals and Windows commands. [Run and verify the optimization](LIMITES.md)

The `optimise` command re-estimates the reduced pricing model and adjusts the very short-dated skew. [PowerShell instructions, held-out strike results and parameter diagnostics](OPTIMISATION.md)

This package prices and calibrates European vanilla options. The full model combines two variance factors, two types of downward jumps and a calendar of announcements. `EtenduReg` fits the same dynamics and selects regularization weights on three inner folds. The program compares each variant with Heston and with the two-factor diffusion on its own.

**On November 24, 2026, `EtenduEcheances` achieved lower RMSE than Heston at all four test expiries.** Overall RMSE on the 42 held-out TXO quotes was 78.51 points for `EtenduEcheances`, 79.12 for the fully affine `EtenduHorloges` and 114.29 for Heston. The earlier `EtenduReg` model remains available and had an RMSE of 81.48. The design of this revision drew on the diagnostics of an initial experiment on the same session. [Results, ablation studies and overnight check](RESULTATS.md) · [Model, numerical methods and selection](MODELE.md)

## Run on Windows with an RTX 3090

Extract the entire ZIP and open PowerShell in the directory containing `Lancer.py`. You need 64-bit Python 3.12, pip and an NVIDIA driver compatible with CUDA 13.0. The launcher displays the path and version of the Python interpreter that will run pip and the calculation. It reuses `.venv` if that environment contains 64-bit CPython 3.12 and pip. Otherwise it creates or reuses `.venv-heston-py312` in the project directory. If an incompatible environment already has that name, the launcher chooses a numeric suffix. You can keep your current PowerShell session open. The launcher installs the local engine wheel and the CuPy 14.2 binary dependencies for CUDA 13.0.2. On first use, NVRTC prepares the two FP64 kernels for the detected GPU. CuPy then caches them. Passing `--arch 86` requires compute capability 8.6 or higher. The first run needs internet access for the dependencies. The quotes are included. [CuPy installation](https://docs.cupy.dev/en/stable/install.html)

```powershell
py -3.12 .\Lancer.py run --backend cuda --arch 86 --objective market --snapshot .\data\20261124.csv.gz --out .\runs\rtx3090
```

Each run uses a new output directory. If you omit `--out`, the program creates a timestamped directory. The command above calibrates the November 24, 2026 panel. For `EtenduEcheances`, the report displays each expiry, its contract count, both RMSEs and the number of expiries won. Omit `--snapshot` to reproduce both sessions and the transfer from 2024 to 2026. The `market` objective balances the expiries and scales errors by the spreads. For the regularized full model, inner validation selects the penalty weights by overall RMSE in points. Use `--objective market --market-regularization legacy` to reproduce the earlier method. Use `--objective points` to fit squared price errors in points directly.

To monitor progress separately, open a second PowerShell window in the same directory. The `status` command needs only the Python standard library and can wait for the first progress file to appear.

```powershell
py -3.12 .\run.py status --out .\runs\rtx3090 --follow
```

The progress display covers both calibration families, the inner folds, penalties and settlement prices.

Depending on the current step, the terminal shows the number of completed stages, date, model, starting point, inner fold, pair of penalty weights and parameter being profiled. Each bar shows the current count, unit and elapsed time. The remaining-time estimate uses observed throughput. For the solver, it estimates the time to the maximum number of objective evaluations. Each Jacobian evaluation batches several additional parameter vectors. If the solver stops early, it reports the reason and the actual count. The program emits a progress update every three seconds during calculations, CUDA initialization and network waits.

Pass `--skip-expiry` to reproduce the previous procedure. The `--objective points` mode still produces the four earlier estimates. The supplied overnight check uses a separate panel from the same date.

```powershell
py -3.12 .\Lancer.py run --backend cuda --arch 86 --objective market --session night --snapshot .\data\20261124.csv.gz --out .\runs\nuit
```

## Reproduce the November 24, 2026 results

The following command rebuilds the panel from the snapshot and futures data, then prices all 176 contracts with the archived parameters and curves for each of the eight directly calibrated models. It checks every price and envelope bound to within 0.0000001 index point and recalculates RMSEs from the matched quotes. The published table covers the 42 held-out options.

```powershell
py -3.12 .\Lancer.py replay --backend cuda --arch 86
```

To re-estimate the parameters from the data, add `--compare-reference table` to the regular-session `run` command. The program compares the outputs after optimization. The `table` level requires matching RMSEs to two decimal places, the published reductions and wins at all four expiries. The `prices` level also checks all eight models and their envelopes contract by contract. The `bytes` level additionally requires identical bytes for all eight price tables and identical parameters and curves. `comparaison_reference.json` records the comparison level and all discrepancies.

## Checks and performance

```powershell
py -3.12 .\Lancer.py doctor --backend cuda --arch 86
py -3.12 .\Lancer.py test --backend cuda --arch 86
py -3.12 .\Lancer.py verify
py -3.12 .\Lancer.py bench --backend cuda --arch 86 --threads 8 --repeat 30
```

The `verify` command recalculates RMSEs from the matched bid–ask quotes, checks the reference calibration parameters after masking held-out data, and verifies 40 prices using independent Fourier inversion and reconstruction of the discrete distributions. The CUDA test compares both engines on identical contracts and parameters. The benchmark measures the CPU/GPU timing ratio on the machine running it. Select the NumPy engine with `--backend cpu`. On Linux, use `python3.12 Lancer.py` with the same arguments.

The original pricing reference results came from the C++ version on Linux. The included CUDA compilation record describes that historical version. With the CuPy engine, `doctor` loads the kernels and `test` runs them, comparing prices against NumPy and the independent inversion. [Verification details](../reference/validation_environnement.json)

## Price your own contracts

The default model for new fits is `EtenduEcheances`. Select the affine two-clock dynamics with `--model EtenduHorloges`. The supplied fit can price the two example contracts without recalibration.

```powershell
py -3.12 .\Lancer.py price --backend cuda --arch 86 --fit .\reference\market\results.json --fit-date 2026-11-24 --model EtenduEcheances --contracts .\examples\contrats.csv
```

The input CSV requires `asof,expiry,forward,strike,side` and accepts the optional fields `discount,id`. ISO timestamps must include their UTC offsets. The valuation date in Taipei must match the date of the calibrated initial states. The output file `valuation.csv` reports the price in index points, implied volatility and event exposure. Use `--events` to test an alternative calendar explicitly.

## Add a trading session

```powershell
py -3.12 .\Lancer.py collect --dir .\captures
```

The download reports the bytes received, checks the schema and retains the TAIFEX trading date and SHA-256 hashes. If TAIFEX revises a file, the program stores it under a distinct name. Replace the date in the following example with the date printed by the downloader. Repeat `--snapshot` to include multiple sessions. The engine sorts the dates and tests transfer from the preceding session in the supplied series.

```powershell
py -3.12 .\Lancer.py run --backend cuda --objective market --snapshot .\captures\20261124.csv.gz
```

The engine automatically detects a futures file named `YYYYMMDD_futures.csv.gz` for the same date. Use one explicit `--futures` path per snapshot if needed. Check the expiries and announcements for any new dates, then supply `--calendar expiries.csv --events events.csv` if necessary. The new models use option settlement prices only within the covered training-strike range. Series missing from the calendar appear in `data_audit.json`. The sources update daily and their license permits redistribution with attribution. [Sources, rights and conventions](../data/ATTRIBUTION.md)

## Output files

| File | Contents |
|---|---|
| `progress.json` and `progress.log` | Atomically updated current status and timestamped run log |
| `results.json` and `metrics.csv` | Parameters, training and test metrics, objectives, numerical checks and regularization weights |
| `DATE/data_audit.json` and `DATE/contracts.csv` | Hashes, exclusions, pair counts, forwards and training/test assignment for each contract |
| `DATE/*_prices.csv` | Market and model prices, spreads, implied volatilities, residuals and sensitivity scenarios |
| `DATE/*_identification.json` | Singular values, parameter bounds reached and profiles with re-optimization |
| `DATE/calibrage_echeances.json` | Pairs used for forwards, fold errors, settlements, surfaces and parameters for each variant |
| `tests.json` | Analytical tests, independent integration and structural test cases |

`reference/comparaison_rmse.json` reports RMSE overall, by expiry and after omitting each expiry in turn. `reference/market/selection_figee.json` contains the calibration obtained after masking the outer test quotes. The files in `reference/market_legacy` retain earlier test prices for paired comparisons.

The `reference/points`, `reference/market` and `reference/night` directories hold the direct fit in points, the regular-session spread-based fit and the overnight check. Affine pricing uses CuPy on GPU or NumPy on CPU. Sparse quadratic projection and model selection run on CPU. Adjustable parameters include `--threads`, `--starts`, `--max-nfev`, `--order`, `--profile-grid`, `--profile-budget`, `--rate`, `--window-days` and `--jump-share`. Run `python run.py run --help` for their settings. From an environment with the dependencies installed, run the data tests with `python -m unittest discover -s tests -v`.
