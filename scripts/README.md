# Data preparation and training scripts

## Active portfolio pipeline

Use Python 3.12 and run the commands from the project root. Install the pinned [development dependencies](../requirements-dev.txt) with `python -m pip install -r requirements-dev.txt`.

1. **Optional: rebuild the prepared dataset.** Restore the ten original `data/nasa_power/raw/<city>/2024.csv` files alongside the [acquisition manifest](../data/nasa_power/metadata/acquisition_manifest.json). Match the original export checksums to reproduce the published sample. Run `python -m scripts.prepare_nasa_power_50k`.
2. **Train both models.** Run `python -m scripts.train_nasa_power_50k`. This reads the exact [prepared CSV](../data/nasa_power/prepared/solar_irradiance_2024_50k.csv) and writes the two Joblib models and training report. With the included CSV, start here and no raw exports or network access are needed.

The preparation and training scripts write back to their existing portfolio output paths. The sampling and model seeds are fixed at `42`. Use the saved report to compare the prepared dataset and model checksums, parameters, and results. [Training report](../models/nasa_power/portfolio_2024/training_report.json)

| Script | Purpose |
| --- | --- |
| [`download_nasa_power.py`](download_nasa_power.py) | Acquires and verifies original NASA POWER CSV exports. The default command covers 2020–2024 for all ten cities. `--verify-only` checks the full local archive without downloading. The acquisition command can update the manifest. |
| [`prepare_nasa_power.py`](prepare_nasa_power.py) | Provides the source, timestamp, and feature validation reused by the portfolio preparer. Run as a script, it prepares the historical multi-year exports. |
| [`prepare_nasa_power_50k.py`](prepare_nasa_power_50k.py) | Verifies and samples the 2024 source files into the portfolio CSV. |
| [`train_nasa_power_50k.py`](train_nasa_power_50k.py) | Splits the portfolio CSV by time within each city, trains and evaluates both regressors, and verifies reloaded predictions. |

## Historical development scripts

| Script | Purpose |
| --- | --- |
| [`split_nasa_power.py`](split_nasa_power.py) | Creates historical training, validation, temporal-test, and geographical-test splits from the multi-year processed data. |
| [`train_nasa_power_baselines.py`](train_nasa_power_baselines.py) | Trains and evaluates the historical baseline models on the earlier development split. |
| [`tune_nasa_power_models.py`](tune_nasa_power_models.py) | Compares historical Random Forest and Histogram Gradient Boosting settings using the earlier development validation data. |
| [`finalize_nasa_power_models.py`](finalize_nasa_power_models.py) | Verifies historical model artifacts, selects compression, freezes the artifacts, and evaluates the earlier holdouts. |

The historical workflow follows acquisition, multi-year preparation, splitting, baseline training, tuning, and final evaluation. It uses local data and intermediate artifacts. Flask runs from the saved portfolio model. Training a new portfolio model from the included CSV uses the active pipeline above.
