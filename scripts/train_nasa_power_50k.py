"""Train two fixed regressors on the 2024 portfolio dataset."""

import json
import os
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from threadpoolctl import threadpool_limits

from . import prepare_nasa_power as prep
from .prepare_nasa_power_50k import DATASET, LOCATIONS, ROWS_PER_LOCATION, SEED, YEAR


OUTPUT = prep.ROOT / "models" / "nasa_power" / "portfolio_2024"


def load_dataset():
    if not DATASET.is_file():
        raise FileNotFoundError(f"Expected {DATASET}. Run python -m scripts.prepare_nasa_power_50k first.")
    frame = pd.read_csv(DATASET)
    if tuple(frame.columns) != prep.PREPARED_COLUMNS:
        raise ValueError("Unexpected dataset column names or order")
    frame["interval_start_utc"] = pd.to_datetime(frame["interval_start_utc"], utc=True, format="%Y-%m-%dT%H:%M:%SZ")
    if (frame.interval_start_utc.isna().any() or not frame.interval_start_utc.dt.year.eq(YEAR).all()
            or frame.duplicated(list(prep.KEY)).any()):
        raise ValueError(f"Missing, non-{YEAR}, or duplicate location/hour keys")
    counts = frame.location_id.value_counts(dropna=False)
    if set(counts.index) != set(LOCATIONS) or not counts.between(2, ROWS_PER_LOCATION).all():
        raise ValueError("Expected 2–5,000 valid records for each of the ten locations")
    for row in frame.loc[:, [*prep.FEATURES, prep.TARGET]].to_numpy(dtype=float):
        prep.validate_prepared(row)
    return frame


def split_dataset(frame):
    ordered = frame.sort_values(list(prep.KEY))
    groups = ordered.groupby("location_id")
    training = groups.cumcount() < groups.interval_start_utc.transform("size") * 4 // 5
    return ordered.loc[training], ordered.loc[~training]


def main():
    frame = load_dataset()
    train, test = split_dataset(frame)
    features = list(prep.FEATURES)
    x_train, y_train = train[features], train[prep.TARGET]
    x_test, y_test = test[features], test[prep.TARGET]
    models = {
        "random_forest": RandomForestRegressor(
            n_estimators=100, max_depth=20, min_samples_leaf=5, min_samples_split=10,
            max_features=0.7, max_samples=0.85, random_state=SEED, n_jobs=1,
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.1, max_leaf_nodes=63, max_depth=10,
            min_samples_leaf=20, l2_regularization=0.1, early_stopping=False, random_state=SEED,
        ),
    }
    report = {
        "dataset": prep.file_details(DATASET, DATASET),
        "features_in_order": features,
        "feature_units_in_order": ["degrees Celsius", "surface kPa", "%", "m/s", *(["dimensionless"] * 5)],
        "target": prep.TARGET,
        "target_unit": "W/m²",
        "rows": len(frame),
        "training_rows": len(train),
        "testing_rows": len(test),
        "split": "Earliest 80% per location for training, remaining hours for testing at the same locations",
        "per_location": {
            city: {
                "training_rows": len(train_rows),
                "testing_rows": len(test_rows),
                "last_training_hour_utc": prep.utc_string(train_rows.interval_start_utc.max()),
                "first_testing_hour_utc": prep.utc_string(test_rows.interval_start_utc.min()),
            }
            for (city, train_rows), (_, test_rows) in zip(train.groupby("location_id"), test.groupby("location_id"))
        },
        "prediction_policy": "Clip raw predictions at zero for scoring, as in Phase 3C; Joblib stores the bare estimator",
        "metric_units": {"mae": "W/m²", "rmse": "W/m²", "r2": "dimensionless", "mean_bias": "W/m² (prediction minus target)"},
        "data_attribution": "data/nasa_power/ATTRIBUTION.md",
        "versions": {name: version(name) for name in ("pandas", "numpy", "scikit-learn", "joblib")},
        "models": {},
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as folder, threadpool_limits(limits=1):
        staged = Path(folder)
        for name, model in models.items():
            model.fit(x_train, y_train)
            raw = model.predict(x_test)
            file = staged / f"{name}.joblib"
            joblib.dump(model, file, compress=("zlib", 3))
            restored = joblib.load(file)
            if list(restored.feature_names_in_) != features or not np.isfinite(raw).all():
                raise ValueError(f"Invalid feature order or predictions from {name}")
            np.testing.assert_array_equal(restored.predict(x_test), raw)
            predicted = raw.clip(min=0)
            report["models"][name] = {
                "artifact": prep.file_details(file, OUTPUT / file.name),
                "parameters": model.get_params(),
                "mae": mean_absolute_error(y_test, predicted),
                "rmse": root_mean_squared_error(y_test, predicted),
                "r2": r2_score(y_test, predicted),
                "mean_bias": float((predicted - y_test).mean()),
                "raw_negative_predictions": int((raw < 0).sum()),
                "verified_reload_predictions": len(x_test),
            }
            print(f"Trained and verified {name}", flush=True)
        metadata = staged / "training_report.json"
        metadata.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        # Publish metadata after both artifacts have passed the reload check.
        for file in (*sorted(staged.glob("*.joblib")), metadata):
            os.replace(file, OUTPUT / file.name)
    print(f"Saved training results to {OUTPUT.relative_to(prep.ROOT)}", flush=True)


if __name__ == "__main__":
    main()
