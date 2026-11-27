# HestonImproveSmileVolatility

**`EtenduEcheances` outperforms the standard Heston model on held-out TXO options in both regular sessions studied.** It had lower root mean squared pricing error (RMSE) against bid–ask midpoints at all four tested expiries on each date. Across the held-out contracts, RMSE fell by **25.57%** on November 15, 2024 (40 contracts) and **31.30%** on November 24, 2026 (42 contracts). Both sessions were examined during development. [Benchmark results](docs/RESULTATS.md)

Abdelmalik Berrada’s study compares Heston with two-factor extensions for European options on Taiwan’s equity index (TXO). It holds out strikes before calibration and evaluates each model on the same test contracts. The pricing engine installs with pip and runs on CPU with NumPy or on GPU with CuPy.

```powershell
git clone https://github.com/malikberrada/HestonImproveSmileVolatility.git
cd HestonImproveSmileVolatility
```

## Download the historical data

From the project root, use 64-bit Python 3.12 to download the data into a new directory and verify the files. Both commands use only the Python standard library.

The command examples use the original CLI names. `telecharger` downloads data, `verifier` checks them and `recalibrer` refits the models. Each command accepts `--help` in English.

```powershell
py -3.12 Donnees.py telecharger --source fournisseur --dossier donnees_telechargees
py -3.12 Donnees.py verifier --dossier donnees_telechargees
```

| Trading session | Options | Futures | Download source |
|---|---:|---:|---|
| November 15, 2024 | 7,388 rows | 2,118 rows | Dated copies of both official CSVs held by the Internet Archive |
| November 24, 2026 | 14,270 rows | 2,194 rows | Dated TAIFEX historical exports converted to the original feed format |

The download checks the SHA-256 hash of the **uncompressed bytes**, the trading date on every row and the record count. It copies the two calendars used in the calculations from `data/` and verifies them separately. To download a single session, add an option such as `--date 2024-11-15`. The data notice lists the manifests, original URLs, conversion rules and attribution. [Data provenance](data/ATTRIBUTION.md)

If a provider is unavailable, the following command retrieves the same snapshots from the `origin` Git remote at the current revision. This also works for a private remote that Git can access. From a ZIP without Git history, pass `--depot` followed by the repository URL or the path to a Git bundle. The reference files in `data/` also support offline verification.

```powershell
py -3.12 Donnees.py telecharger --source depot --dossier donnees_telechargees
```

## Reproduce the results

To check all 82 contracts using the reference prices and downloaded data, run the following command. It reads the original TAIFEX quotes, checks the frozen predictions and the certificates for each expiry, and recalculates the RMSEs and the number of prices inside the bid–ask spread.

```powershell
py -3.12 Reproduire.py verifier --donnees donnees_telechargees
```

To **re-estimate the parameters from the data** on an RTX 3090, use the command below. The launcher sets up Python 3.12, installs pip dependencies and selects CuPy for CUDA 13. The NVIDIA driver must support CUDA 13. CPU runs use the same calibration code with NumPy and SciPy. Both backends run without CMake.

```powershell
py -3.12 Reproduire.py recalibrer --backend cuda --arch 86 --donnees donnees_telechargees --out runs/reproduction_gpu
```

On Linux or macOS, use `python3.12` in place of `py -3.12`. On Linux, the following commands download the data and recalibrate on CPU.

```bash
python3.12 Donnees.py telecharger --source fournisseur --dossier donnees_telechargees
python3.12 Reproduire.py recalibrer --backend cpu --donnees donnees_telechargees --out runs/reproduction_cpu
```

Recalibration runs `Lancer.py run --objective market` for both dates, then `Lancer.py par-contrat` for each date. It verifies the results and writes `rmse_par_contrat.csv` to the output directory. Choose a new directory for each run or omit `--out` for a timestamped name. To verify a completed run again, use `Reproduire.py verifier --calcul runs/reproduction_cpu --donnees donnees_telechargees`. If you omit `--donnees`, both commands read from `data/`.

## Expected results

RMSE is in index points. A and B are the two contract-level calibrations. Their fast mean-reversion speeds are 104.8 and 120 per year, corresponding to half-lives of 2.414 and 2.108 days.

| Trading session | Held-out contracts | Heston | EtenduEcheances | A | B | Prices inside the spread, Heston / B |
|---|---:|---:|---:|---:|---:|---:|
| November 15, 2024 | 40 | 35.16 | 26.17 | 26.69 | 26.56 | 18 / 24 |
| November 24, 2026 | 42 | 114.29 | 78.51 | 79.66 | 78.49 | 22 / 35 |

The contract-level calibration B also outperformed Heston on overall pricing RMSE in both sessions. On November 24, 2026, B reduced overall RMSE by 31.32% and had lower RMSE at three of the four expiries. Of the 42 contracts, 33 had both A and B inside the spread, two had only B inside and seven had neither. [Results by expiry](reference/rmse_par_contrat.csv) · [Half-life analysis](docs/PAR_CONTRAT.md)

## Repository layout and tests

| Path | Contents |
|---|---|
| [data/](data/) | Four snapshots, manifests, calendars and provenance |
| [hr/](hr/) and [moteur_pip/](moteur_pip/) | Calibration code, solvers, pricing engine source and corresponding pip wheel |
| [reference/](reference/) | Heston and alternative model calibrations, tables and numerical checks |
| [reference_contrats/](reference_contrats/) | Reference results for both contract-level calibrations on CPU |
| [reference_gpu/20261124/](reference_gpu/20261124/) | CuPy run on an RTX 3090, including predictions and the log supplied by the author |
| [User guide](docs/GUIDE.md) | Pricing individual contracts, replaying results, collecting new sessions and running the specialist commands |

From an active 64-bit Python 3.12 environment, install the dependencies and run the pricing checks.

```bash
python -m pip install --only-binary=:all: -r requirements.txt
python -m unittest discover -s tests -v
python Verifier_contrats.py reference_gpu/20261124 --recalculer
```

The [TXO replication workflow](.github/workflows/reproduction.yml) runs the checks on Linux and Windows. A manual run can also perform a full CPU recalibration. To recreate the portable ZIP for this version, run `python Generer_archive.py --out ../HestonImproveSmileVolatility-source.zip` in a Python environment, choosing a new output file. `SHA256SUMS` lists the hashes of the distributed files.
