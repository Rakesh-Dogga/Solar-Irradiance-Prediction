# Local automated tests

The Python `unittest` suite checks that changes to weather input, feature engineering, model inference, or the training pipeline preserve expected behavior. The latest local run recorded **105 passed and 0 failed**. This README is the only file under `tests/` included in the public repository.

## Coverage

- **Flask prediction** checks the saved model, cache and missing-file behavior, feature order, unit conversions, non-finite and negative outputs, and the manual, automatic, and weather autofill endpoints. Automatic weather tests use mocked Open-Meteo responses.
- **Feature and weather validation** checks input bounds, including rejection of zero and negative pressure and acceptance of positive decimals, wind direction wraparound, nighttime encoding, local time parsing, and responses to missing or invalid weather data and network failures.
- **Dataset and preprocessing** checks historical CSV schemas, missing and duplicate values, chronological splits, NASA POWER source checksums, hourly timestamps, daylight calculations, and target leakage safeguards.
- **Historical model pipeline** checks baseline training, tuning guardrails, evaluation metrics, artifact integrity, compression, and prediction parity on controlled inputs.

## Local files

Test scripts stay local to keep the public portfolio focused on the app and its reproducible training pipeline. Some tests use historical files outside `tests/`:

- `data/Solar_Prediction.csv`, `data/prepared_dataset.csv`, `data/splits/train.csv`, and `data/splits/test.csv` are excluded because their redistribution rights are unverified.
- The NASA POWER source-integrity tests read the [acquisition manifest](../data/nasa_power/metadata/acquisition_manifest.json) and a raw CSV under `data/nasa_power/raw/`. The raw exports stay local to keep the public repository small. The manifest remains public.
- Model-loading tests exercise the included [Histogram Gradient Boosting model](../models/nasa_power/portfolio_2024/hist_gradient_boosting.joblib).

Browser geolocation permissions and visual rendering are checked separately from the backend suite. Flask runs independently of the test scripts and local-only fixtures.
