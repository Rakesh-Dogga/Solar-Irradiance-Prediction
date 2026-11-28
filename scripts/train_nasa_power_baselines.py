"""Train and compare fixed NASA POWER regressors on development data only."""

import ctypes
import io
import json
import os
import platform
import shutil
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zoneinfo import ZoneInfo, reset_tzpath

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

if __package__:
    from . import prepare_nasa_power as prep
    from . import split_nasa_power as split
else:
    import prepare_nasa_power as prep
    import split_nasa_power as split


ARTIFACTS = prep.ROOT / "models/nasa_power/baselines"
REPORTS = prep.ROOT / "reports/nasa_power/phase_3a"
REPORT = REPORTS / "baseline_training_report.json"
DATASETS = {"train": frozenset((2020, 2021, 2022)), "validation": frozenset((2023,))}
UNITS = dict(zip(prep.FEATURES, ("°C", "surface kPa", "%", "m/s", *("dimensionless",) * 5)))
SEED = 42
SINGLE_REPETITIONS = 100
BATCH_REPETITIONS = 10
BATCH_SIZE = 1000
SOUTHERN = frozenset(("sydney", "cape_town"))


def environment():
    memory = {}
    if platform.system() == "Windows":
        status = (ctypes.c_uint64 * 8)()
        status[0] = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            memory = {"physical_bytes": status[1], "available_physical_bytes": status[2]}
    cpu = os.cpu_count() or 1
    available = memory.get("available_physical_bytes", 0)
    workers = 2 if cpu >= 2 and available >= 2 * 1024**3 else 1
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "versions": {name: version(name) for name in
                     ("numpy", "pandas", "scikit-learn", "scipy", "joblib", "threadpoolctl", "tzdata")},
        "logical_cpus": cpu, "disk_free_bytes": shutil.disk_usage(prep.ROOT).free,
        "physical_memory_bytes": memory.get("physical_bytes", "unrecorded"),
        "available_physical_memory_bytes": memory.get("available_physical_bytes", "unrecorded"),
        "peak_process_memory_bytes": "unrecorded", "native_threads": 1, "forest_workers": workers,
        "worker_decision": "Two forest workers only with at least two logical CPUs and 2 GiB available RAM",
    }


def approved_path(name):
    if name not in DATASETS:
        raise ValueError(f"Unauthorized development partition: {name}")
    return split.SPLITS / f"{name}.csv"


def verify_schema(report):
    if report["status"] != "complete" or tuple(report["feature_order"]) != prep.FEATURES:
        raise ValueError("The preprocessing report does not approve this feature schema")
    for feature in prep.FEATURES[:4]:
        if report["units"].get(feature) != UNITS[feature]:
            raise ValueError(f"Unexpected preprocessing unit for {feature}")
    if (report["units"].get(prep.TARGET) != "W/m²"
            or not report["target_definition"].startswith("Hourly mean global horizontal irradiance")):
        raise ValueError("Unexpected preprocessing target definition or unit")


def validate_frame(frame, name, expected_counts):
    if tuple(frame.columns) != prep.PREPARED_COLUMNS:
        raise ValueError("Unexpected prepared schema or feature order")
    if frame.isna().any().any() or not np.isfinite(frame[[*prep.FEATURES, prep.TARGET]].to_numpy()).all():
        raise ValueError("Missing or nonfinite values in the approved schema")
    if frame.duplicated(list(prep.KEY)).any():
        raise ValueError("Duplicate observation identifier")
    if not frame[prep.KEY[1]].str.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:00:00Z").all():
        raise ValueError("Invalid UTC hourly interval identifier")
    stamps = pd.to_datetime(frame[prep.KEY[1]], utc=True)
    if not set(frame.location_id) <= split.DEVELOPMENT or not set(stamps.dt.year) <= DATASETS[name]:
        raise ValueError(f"Unauthorized location or UTC year for {name}")
    counts = frame.groupby([frame.location_id, stamps.dt.year]).size()
    if counts.to_dict() != expected_counts:
        raise ValueError(f"Incorrect counts by location and year for {name}")
    if ((frame[prep.TARGET] < 0).any() or (frame.Temperature <= -273.15).any()
            or not frame.Pressure.between(0, 120, inclusive="right").all()
            or not frame.Humidity.between(0, 100).all() or (frame.Speed < 0).any()
            or (frame[list(prep.FEATURES[4:8])].abs() > 1 + 1e-12).any().any()
            or not (frame.DaylightPosition.eq(-1) | frame.DaylightPosition.between(0, 1)).all()):
        raise ValueError(f"Invalid physical measurement or derived feature in {name}")
    return stamps


def load_dataset(name, report):
    path = approved_path(name)
    entry = report["outputs"][path.name]
    payload = path.read_bytes()
    if (entry["path"] != path.relative_to(prep.ROOT).as_posix()
            or len(payload) != entry["file_size_bytes"]
            or prep.acquisition.sha256(payload) != entry["sha256"]):
        raise ValueError(f"File path, size or SHA-256 mismatch for {name}")
    frame = pd.read_csv(io.BytesIO(payload))
    counts = {(city, year): prep.acquisition.expected_hours(year)
              for city in split.DEVELOPMENT for year in DATASETS[name]}
    stamps = validate_frame(frame, name, counts)
    if len(frame) != split.EXPECTED_COUNTS[name]:
        raise ValueError(f"Unexpected total observation count for {name}")
    return frame, stamps, {**entry, "observations": len(frame), "years_utc": sorted(DATASETS[name]),
                           "location_year_counts": {f"{city}/{year}": count
                                                    for (city, year), count in sorted(counts.items())}}


def ensure_disjoint(train, validation):
    overlap = pd.MultiIndex.from_frame(train[list(prep.KEY)]).intersection(
        pd.MultiIndex.from_frame(validation[list(prep.KEY)])
    )
    if len(overlap):
        raise ValueError("Training and validation identifiers overlap")


def estimators(workers):
    return {
        "linear_regression": LinearRegression(fit_intercept=True),
        "decision_tree": DecisionTreeRegressor(
            criterion="squared_error", max_depth=12, min_samples_leaf=10, random_state=SEED),
        "random_forest": RandomForestRegressor(
            n_estimators=100, criterion="squared_error", max_depth=16, min_samples_leaf=10,
            max_features=1.0, bootstrap=True, random_state=SEED, n_jobs=workers),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            loss="squared_error", learning_rate=0.1, max_iter=200, max_leaf_nodes=31,
            min_samples_leaf=20, l2_regularization=0.0, early_stopping=False, random_state=SEED),
    }


def fit_model(model, training):
    started = perf_counter()
    model.fit(training[list(prep.FEATURES)], training[prep.TARGET])
    return perf_counter() - started


def metrics(actual, prediction):
    count = len(actual)
    if not count:
        return dict.fromkeys(("mae", "rmse", "r2", "mbe")) | {"observations": 0}
    error = prediction - actual
    mse = np.mean(error**2)
    variance = np.var(actual)
    return {"observations": count, "mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(mse)),
            "r2": float(1 - mse / variance) if count > 1 and variance > 0 else None,
            "mbe": float(np.mean(error))}


def subsets(actual, daylight):
    positive = actual > 0
    outside = daylight == -1
    return {"positive_irradiance": positive, "zero_irradiance": actual == 0,
            "midpoint_daylight": (0 <= daylight) & (daylight <= 1),
            "midpoint_outside_daylight": outside, "positive_outside_midpoint_daylight": positive & outside,
            "ghi_at_least_200": actual >= 200}


def ranges(actual):
    return {"No sunlight": actual == 0, "Poor": (actual > 0) & (actual < 200),
            "Low": (200 <= actual) & (actual < 500), "Moderate": (500 <= actual) & (actual < 800),
            "Very good": (800 <= actual) & (actual < 1000), "Optimal": actual >= 1000}


def evaluate(actual, prediction, daylight):
    if prediction.shape != actual.shape:
        raise ValueError(f"Unexpected prediction shape: {prediction.shape}")
    nonfinite = int((~np.isfinite(prediction)).sum())
    if nonfinite:
        raise ValueError(f"Candidate returned {nonfinite} nonfinite predictions")
    error = prediction - actual
    report = {"prediction_diagnostics": {
        "min": float(prediction.min()), "max": float(prediction.max()), "mean": float(prediction.mean()),
        "negative": int((prediction < 0).sum()), "zero": int((prediction == 0).sum()),
        "positive": int((prediction > 0).sum()), "nonfinite": nonfinite,
        "min_error": float(error.min()), "max_error": float(error.max()),
        "max_absolute_error": float(np.abs(error).max()), "p99_absolute_error": float(np.quantile(np.abs(error), .99)),
    }}
    for policy, estimates in (("raw", prediction), ("nonnegative", np.maximum(prediction, 0))):
        report[policy] = {"overall": metrics(actual, estimates), "subsets": {
            name: metrics(actual[mask], estimates[mask]) for name, mask in subsets(actual, daylight).items()
        }}
    return report


def local_groups(validation, stamps, zones):
    reset_tzpath(())
    ZoneInfo.clear_cache()
    months = np.full(len(validation), "", dtype="U7")
    seasons = np.full(len(validation), "", dtype="U9")
    for city in sorted(split.DEVELOPMENT):
        select = validation.location_id.eq(city).to_numpy()
        local = (stamps[select] + pd.Timedelta(minutes=30)).dt.tz_convert(ZoneInfo(zones[city]))
        months[select] = local.dt.strftime("%Y-%m")
        labels = ("summer", "autumn", "winter", "spring") if city in SOUTHERN else (
            "winter", "spring", "summer", "autumn")
        seasons[select] = np.asarray(labels)[(local.dt.month.to_numpy() % 12) // 3]
    return months, seasons


def grouped_metrics(validation, actual, prediction, months, seasons):
    location = validation.location_id.to_numpy()
    all_subsets = subsets(actual, validation.DaylightPosition.to_numpy())
    result = {}
    for policy, estimate in (("raw", prediction), ("nonnegative", np.maximum(prediction, 0))):
        by_location = {}
        for name in sorted(set(location)):
            mask = location == name
            entry = metrics(actual[mask], estimate[mask])
            for subset in ("positive_irradiance", "midpoint_daylight", "zero_irradiance"):
                include = mask & all_subsets[subset]
                entry[f"{subset}_mae"] = metrics(actual[include], estimate[include])["mae"]
            by_location[name] = entry
        location_maes = {name: entry["mae"] for name, entry in by_location.items()}
        result[policy] = {
            "location": by_location,
            "local_month": {name: metrics(actual[months == name], estimate[months == name])
                            for name in sorted(set(months))},
            "season": {name: metrics(actual[seasons == name], estimate[seasons == name])
                       for name in sorted(set(seasons))},
            "irradiance_range": {name: metrics(actual[mask], estimate[mask])
                                 for name, mask in ranges(actual).items()},
            "location_summary": {"mean_mae": float(np.mean(list(location_maes.values()))),
                                 "population_std_mae": float(np.std(list(location_maes.values()))),
                                 "best_location": min(location_maes, key=location_maes.get),
                                 "worst_location": max(location_maes, key=location_maes.get)},
        }
    return result


def complexity(model):
    if isinstance(model, DecisionTreeRegressor):
        return {"depth": int(model.get_depth()), "nodes": int(model.tree_.node_count),
                "leaves": int(model.get_n_leaves())}
    if isinstance(model, RandomForestRegressor):
        trees = model.estimators_
        depths = [tree.get_depth() for tree in trees]
        return {"estimators": len(trees), "depth_min": int(min(depths)), "depth_max": int(max(depths)),
                "depth_mean": float(np.mean(depths)), "nodes": int(sum(tree.tree_.node_count for tree in trees)),
                "leaves": int(sum(tree.get_n_leaves() for tree in trees))}
    if isinstance(model, HistGradientBoostingRegressor):
        stages = [tree for stage in model._predictors for tree in stage]
        return {"iterations": int(model.n_iter_), "trees_per_iteration": int(model.n_trees_per_iteration_),
                "total_leaves": int(sum(tree.get_n_leaf_nodes() for tree in stages)),
                "max_actual_depth": int(max(tree.get_max_depth() for tree in stages))}
    return {"coefficient_count": len(model.coef_), "matrix_rank": int(model.rank_)}


def latency(model, sample, repetitions):
    model.predict(sample)
    elapsed = []
    for _ in range(repetitions):
        started = perf_counter()
        model.predict(sample)
        elapsed.append((perf_counter() - started) * 1000)
    return {"observations": len(sample), "repetitions": repetitions,
            "median_ms": float(np.median(elapsed)), "p95_ms": float(np.quantile(elapsed, .95))}


def serialize_and_benchmark(model, path, sample):
    expected = model.predict(sample)
    with TemporaryDirectory(prefix=".joblib-", dir=path.parent) as folder:
        staged = Path(folder) / path.name
        joblib.dump(model, staged, compress=0)
        started = perf_counter()
        loaded = joblib.load(staged)
        load_seconds = perf_counter() - started
        actual = loaded.predict(sample)
        delta = float(np.max(np.abs(expected - actual)))
        if (tuple(loaded.feature_names_in_) != prep.FEATURES
                or not np.allclose(expected, actual, rtol=0, atol=1e-10)):
            raise ValueError(f"Serialization prediction parity failed for {path.name}")
        benchmark = {"load_seconds": load_seconds, "single": latency(loaded, sample.iloc[:1], SINGLE_REPETITIONS),
                     "batch": latency(loaded, sample, BATCH_REPETITIONS)}
        os.replace(staged, path)
    return {"compression": 0, "format": "Joblib", "parity_sample_count": len(sample),
            "parity_max_abs_delta_w_m2": delta, "parity_absolute_tolerance_w_m2": 1e-10}, benchmark


def compare_row(name, result):
    row = {"algorithm": name, "kind": result["kind"]}
    for partition in DATASETS:
        for policy in ("raw", "nonnegative"):
            for metric, value in result[partition][policy]["overall"].items():
                row[f"{partition}_{policy}_{metric}"] = value
        row[f"{partition}_negative_predictions"] = result[partition]["prediction_diagnostics"]["negative"]
    for subset, values in result["validation"]["raw"]["subsets"].items():
        row[f"validation_raw_{subset}_mae"] = values["mae"]
    timing = result.get("measurements", {})
    row.update({
        "training_seconds": timing.get("training_seconds"),
        "validation_prediction_seconds": timing.get("validation_prediction_seconds"),
        "model_size_bytes": result.get("artifact", {}).get("file_size_bytes"),
        "model_load_seconds": timing.get("load_seconds"),
        "single_median_ms": timing.get("single", {}).get("median_ms"),
        "single_p95_ms": timing.get("single", {}).get("p95_ms"),
        "batch_median_ms": timing.get("batch", {}).get("median_ms"),
    })
    return row


def write_reports(report):
    candidates = report["results"]
    comparison = [compare_row(name, result) for name, result in candidates.items()]
    prep.acquisition.atomic_write(REPORTS / "baseline_comparison.csv",
                                  pd.DataFrame(comparison).to_csv(index=False, lineterminator="\n").encode("utf-8"))
    for group, filename in (("location", "location_metrics.csv"), ("local_month", "monthly_metrics.csv"),
                            ("irradiance_range", "irradiance_range_metrics.csv")):
        rows = [{"algorithm": name, "prediction_policy": policy, group: label, **values}
                for name, result in candidates.items()
                for policy, diagnostics in result.get("validation_groups", {}).items()
                for label, values in diagnostics[group].items()]
        prep.acquisition.atomic_write(REPORTS / filename,
                                      pd.DataFrame(rows).to_csv(index=False, lineterminator="\n").encode("utf-8"))
    output_paths = [path for path in REPORTS.glob("*.csv")] + [
        prep.ROOT / result["artifact"]["path"] for result in candidates.values() if "artifact" in result
    ]
    report["output_checksums"] = {path.name: prep.file_details(path, path) for path in sorted(output_paths)}
    # Fail on accidental NaN in the published JSON.
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    prep.acquisition.atomic_write(REPORT, payload.encode("utf-8"))


def main():
    info = environment()
    preprocessing = json.loads(prep.REPORT.read_text(encoding="utf-8"))
    verify_schema(preprocessing)
    if prep.digest(prep.MANIFEST) != preprocessing["input_manifest_sha256"]:
        raise ValueError("Acquisition manifest no longer matches preprocessing provenance")
    train, _, train_info = load_dataset("train", preprocessing)
    validation, stamps, validation_info = load_dataset("validation", preprocessing)
    ensure_disjoint(train, validation)
    manifest = json.loads(prep.MANIFEST.read_text(encoding="utf-8"))
    zones = {entry["location"]: entry["iana_timezone"] for entry in manifest["downloads"].values()}
    if any(zones[city] != prep.acquisition.LOCATIONS[city][2] for city in split.DEVELOPMENT):
        raise ValueError("Development timezone metadata disagrees with acquisition configuration")
    if info["versions"]["tzdata"] != preprocessing["versions"]["tzdata"]:
        raise ValueError("Timezone package differs from the verified preprocessing run")
    months, seasons = local_groups(validation, stamps, zones)
    x_train, x_val = (frame[list(prep.FEATURES)] for frame in (train, validation))
    y_train, y_val = (frame[prep.TARGET].to_numpy() for frame in (train, validation))
    day_train, day_val = (frame.DaylightPosition.to_numpy() for frame in (train, validation))
    sample = x_val.iloc[np.linspace(0, len(x_val)-1, BATCH_SIZE, dtype=int)]
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "in_progress", "utc_started": datetime.now(timezone.utc).isoformat(),
        "environment": info, "datasets": {"train": train_info, "validation": validation_info},
        "integrity": {"preprocessing_report_sha256": prep.digest(prep.REPORT),
                      "manifest_sha256": prep.digest(prep.MANIFEST), "disjoint": True,
                      "checks": "paths, hashes, sizes, schema, counts, row identifiers, values, provenance and units passed",
                      "reserved_observations_read": False, "fitted_partitions": ["train"], "learned_preprocessing": "none"},
        "features": prep.FEATURES, "feature_units": UNITS, "target": prep.TARGET,
        "target_definition": preprocessing["target_definition"], "seed": SEED, "results": {}, "failures": {},
        "grouping": {"local_month": "Civil midpoint YYYY-MM, including UTC-year rollover into adjacent local months",
                     "seasons": "Local DJF/MAM/JJA/SON, season names reversed for Sydney and Cape Town"},
        "benchmark": {"timer": "perf_counter", "hardware": "local host only", "warmup": 1,
                      "sample": "1,000 evenly spaced validation rows; first of those for single inference",
                      "load_trials": 1, "cache_condition": "just serialized; OS cache not reset"},
        "attribution": preprocessing["source_attribution"],
        "limitations": ["Training and validation represent coarse, gridded hourly weather and GHI.",
                        "Validation is future-year performance at seen locations.",
                        "Local benchmark does not establish cloud performance or bundle compatibility.",
                        "Nonnegative predictions are diagnostic only; no upper or night-only clamp."],
        "test_results": "unrecorded", "file_integrity_verification": "unrecorded",
    }
    for name, value in (("training_mean", float(y_train.mean())), ("zero_irradiance", 0.0)):
        report["results"][name] = {"kind": "reference", "constant_prediction": value,
                                   "train": evaluate(y_train, np.full_like(y_train, value), day_train),
                                   "validation": evaluate(y_val, np.full_like(y_val, value), day_val)}
    candidates = estimators(info["forest_workers"])
    with threadpool_limits(limits=1):
        for name in tuple(candidates):
            model = candidates.pop(name)
            print(f"Fitting {name} on {len(train):,} rows", flush=True)
            try:
                train_seconds = fit_model(model, train)
                if tuple(model.feature_names_in_) != prep.FEATURES:
                    raise ValueError("Estimator did not preserve approved named feature order")
                prediction_train = model.predict(x_train)
                started = perf_counter()
                prediction_val = model.predict(x_val)
                validation_seconds = perf_counter() - started
                training_metrics = evaluate(y_train, prediction_train, day_train)
                validation_metrics = evaluate(y_val, prediction_val, day_val)
                groups = grouped_metrics(validation, y_val, prediction_val, months, seasons)
                shape = complexity(model)
                path = ARTIFACTS / f"{name}.joblib"
                serialization, benchmark = serialize_and_benchmark(model, path, sample)
                artifact = {**prep.file_details(path, path), **serialization,
                            "class": type(model).__name__, "hyperparameters": model.get_params(),
                            "file_size_mib": path.stat().st_size / 1024**2, "features": prep.FEATURES,
                            "training_observations": len(train), "training_sha256": train_info["sha256"],
                            "validation_sha256": validation_info["sha256"], "python": info["python"],
                            "scikit_learn": info["versions"]["scikit-learn"], "joblib": info["versions"]["joblib"]}
                gap = {metric: validation_metrics["raw"]["overall"][metric] - training_metrics["raw"]["overall"][metric]
                       for metric in ("mae", "rmse", "r2", "mbe")}
                report["results"][name] = {
                    "kind": "estimator", "train": training_metrics, "validation": validation_metrics,
                    "validation_groups": groups, "validation_minus_training_raw": gap,
                    "complexity": shape, "artifact": artifact,
                    "measurements": {"training_seconds": train_seconds,
                                     "validation_prediction_seconds": validation_seconds, **benchmark},
                }
                print(f"  Validation MAE {validation_metrics['raw']['overall']['mae']:.3f} W/m²", flush=True)
            except (ValueError, RuntimeError, OSError, MemoryError) as exc:
                report["failures"][name] = {"error": str(exc), "hyperparameters": model.get_params()}
                print(f"  FAILED: {exc}", flush=True)
            finally:
                # The fitted estimator is released before fitting the next candidate.
                del model
            write_reports(report)
    report["status"] = "incomplete" if report["failures"] else "complete"
    report["utc_finished"] = datetime.now(timezone.utc).isoformat()
    write_reports(report)
    return int(bool(report["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
