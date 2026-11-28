"""Compress, freeze and independently evaluate the approved NASA POWER models."""

import argparse
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from importlib.metadata import distribution, version
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo, reset_tzpath

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_info, threadpool_limits

if __package__:
    from . import tune_nasa_power_models as tuning
else:
    import tune_nasa_power_models as tuning


b = tuning.baseline
p = tuning.prep
RF, HGB = tuning.RF, tuning.HGB
FINAL = p.ROOT / "models/nasa_power/final"
REPORTS = p.ROOT / "reports/nasa_power/phase_3c"
FREEZE = FINAL / "freeze_manifest.json"
REPORT = REPORTS / "final_evaluation_report.json"
LEVELS = (0, 1, 3, 6, 9)
PARITY = 1e-10
MIB = 1024**2
GITHUB_LIMIT = 100 * MIB
PREFERRED_SIZE = 10 * MIB
EXPECTED = {
    RF: ("rf_s1_06", RandomForestRegressor,
         {"n_estimators": 100, "criterion": "squared_error", "max_depth": 20, "min_samples_leaf": 5,
          "min_samples_split": 10, "max_features": 0.7, "max_samples": 0.85, "bootstrap": True, "random_state": 42}),
    HGB: ("hgb_s1_05", HistGradientBoostingRegressor,
          {"loss": "squared_error", "max_iter": 200, "learning_rate": 0.1, "max_leaf_nodes": 63,
           "max_depth": 10, "min_samples_leaf": 20, "l2_regularization": 0.1, "early_stopping": False, "random_state": 42}),
}
ROLES = {"preferred_deployment": HGB, "accuracy_comparator": RF}
POLICY = "radiation_w_m2 = max(0.0, raw_prediction_w_m2)"
SCOPE = {
    "temporal_test": (b.split.DEVELOPMENT, (2024,), 70_272),
    "geographical_test": (b.split.HOLDOUTS, tuple(range(2020, 2025)), 87_696),
}
REVIEW = {
    "temporal_test": {"mae_max": 40, "rmse_max": 90, "r2_min": 0.90, "abs_mbe_max": 15, "daylight_mae_max": 80},
    "geographical_test": {"mae_max": 60, "rmse_max": 120, "r2_min": 0.80, "abs_mbe_max": 30, "daylight_mae_max": 120},
}
ENGINEERING = {"size_mib": 10, "single_median_ms": 10, "single_p95_ms": 25, "reload_median_ms": 250}
CRITERIA = {
    "integrity": ["trusted checksums", "deserialization", "exact feature order and units", "unchanged hyperparameters",
                  "lossless parity", "finite raw", "nonnegative final", "holdout membership", "no fitting or tuning"],
    "review": REVIEW, "preferred_engineering": ENGINEERING, "check_geographical_locations_individually": True,
}
COMPRESSION_POLICY = {
    "levels": list(LEVELS), "reject_failed_parity": True, "preferred_bytes": PREFERRED_SIZE,
    "prefer_strictly_below_bytes": GITHUB_LIMIT, "material_size_savings_fraction": .05,
    "material_reload_change_fraction": .10, "minimum_material_reload_change_ms": 5,
    "comparison": "Choose the best available size tier. Traverse eligible levels from lowest to highest. "
                  "Prefer stronger compression when it saves at least 5% without materially slower loading, "
                  "when it materially improves reload, or when it saves at least 10% despite slower reload. "
                  "The size tier takes precedence over incremental tolerances.",
}
SOURCES = {
    "github": "https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github",
    "vercel_limits": "https://vercel.com/docs/functions/limitations",
    "vercel_python": "https://vercel.com/docs/functions/runtimes/python",
}


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def encode_json(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=tuning.json_default) + "\n").encode("utf-8")


def environment():
    info = b.environment()
    info["versions"]["astral"] = version("astral")
    info["native_before_limit"] = [{key: item[key] for key in ("user_api", "internal_api", "num_threads", "version")}
                                   for item in threadpool_info()]
    check = subprocess.run([sys.executable, "-B", "-m", "pip", "--disable-pip-version-check", "check"],
                           capture_output=True, text=True, check=True)
    info["pip_check"] = check.stdout.strip()
    return info


def check_estimator(model, name, params):
    required = EXPECTED[name][2]
    if (type(model) is not EXPECTED[name][1] or tuple(model.feature_names_in_) != p.FEATURES
            or model.get_params() != params or any(params.get(key) != val for key, val in required.items())):
        raise ValueError(f"Estimator class, features or hyperparameters differ: {name}")
    if name == RF and params.get("n_jobs") not in (1, 2):
        raise ValueError("Forest workers exceed the approved settings")
    check_is_fitted(model)


def state_sha256(model):
    """Hash fitted tree fields and prediction state while ignoring struct padding."""
    digest = hashlib.sha256()

    def update(array):
        if array is None:
            digest.update(b"None")
            return
        value = np.asarray(array)
        digest.update(repr((value.shape, value.dtype.descr if value.dtype.names else value.dtype.str)).encode())
        if value.dtype.names:
            for field in value.dtype.names:
                update(value[field])
        else:
            digest.update(np.ascontiguousarray(value).tobytes())

    if isinstance(model, RandomForestRegressor):
        update([model.n_outputs_, model.n_features_in_, len(model.estimators_)])
        for estimator in model.estimators_:
            tree = estimator.tree_.__getstate__()
            update(tree["nodes"])
            update(tree["values"])
    else:
        update(model._baseline_prediction)
        update(model.is_categorical_)
        update(model._bin_mapper.n_bins_non_missing_)
        for thresholds in model._bin_mapper.bin_thresholds_:
            update(thresholds)
        for iteration in model._predictors:
            for tree in iteration:
                update(tree.nodes)
                update(tree.binned_left_cat_bitsets)
                update(tree.raw_left_cat_bitsets)
    return digest.hexdigest()


def tuned_record(report, name, integrity, env):
    item = report["selected_artifacts"][name]
    path = tuning.MODELS / f"{name}_tuned.joblib"
    if (item["candidate_id"] != EXPECTED[name][0] or item["path"] != path.relative_to(p.ROOT).as_posix()
            or item["training_observations"] != 210_432 or item["training_sha256"] != integrity["train"]["sha256"]
            or item["validation_sha256"] != integrity["validation"]["sha256"] or tuple(item["features"]) != p.FEATURES
            or item["feature_units"] != b.UNITS or item["target"] != p.TARGET
            or item["target_definition"] != "Hourly mean global horizontal irradiance in W/m²"):
        raise ValueError(f"Phase 3B artifact provenance differs: {name}")
    for key in ("python", "scikit-learn", "numpy", "pandas", "scipy", "joblib", "tzdata"):
        actual = env["python"] if key == "python" else env["versions"][key]
        if item["versions"].get(key) != actual:
            raise ValueError(f"Dependency mismatch for {name}: {key}")
    model, _ = tuning.verified_load(path, item)
    check_estimator(model, name, item["hyperparameters"])
    if type(model).__name__ != item["class"]:
        raise ValueError(f"Estimator class differs from Phase 3B metadata: {name}")
    return model, item


def development_samples(frame):
    """Draw 1,200 deterministic observations across city, GHI band and daylight."""
    target = frame[p.TARGET].to_numpy()
    groups = pd.DataFrame({
        "city": frame.location_id, "band": np.select(
            [target == 0, target < 200, target < 500, target < 800, target < 1000], [0, 1, 2, 3, 4], default=5),
        "daylight": frame.DaylightPosition.ne(-1),
    }).groupby(["city", "band", "daylight"], sort=True).indices
    rng = np.random.default_rng(42)
    streams = [rng.permutation(indices) for indices in groups.values()]
    selected = []
    for offset in range(max(map(len, streams))):
        selected.extend(group[offset] for group in streams if offset < len(group))
        if len(selected) >= 1200:
            break
    fields = frame.iloc[sorted(selected[:1200])]
    if len(fields) < 1200:
        raise ValueError("Insufficient development observations for representative parity sample")
    return fields[list(p.FEATURES)], {
        "observations": len(fields), "locations": sorted(set(fields.location_id)),
        "subsets": {name: int(mask.sum()) for name, mask in
                    b.subsets(fields[p.TARGET].to_numpy(), fields.DaylightPosition.to_numpy()).items()},
        "irradiance_ranges": {name: int(mask.sum()) for name, mask in b.ranges(fields[p.TARGET].to_numpy()).items()},
        "seed": 42, "strategy": "Round-robin seeded city, GHI band and midpoint daylight strata",
    }


def load_repeated(path, trials=3):
    elapsed = []
    for _ in range(trials):
        started = perf_counter()
        model = joblib.load(path)
        elapsed.append((perf_counter() - started) * 1000)
        del model
    return {"reload_ms": elapsed, "reload_median_ms": float(np.median(elapsed)), "reload_repetitions": trials,
            "cache_conditions": "Local filesystem cache left in place"}


def parity_check(model, name, original, sample, expected, structure, state):
    check_estimator(model, name, original["hyperparameters"])
    actual = model.predict(sample)
    delta = float(np.max(np.abs(expected - actual)))
    clipped_delta = float(np.max(np.abs(np.maximum(expected, 0) - np.maximum(actual, 0))))
    same_structure = b.complexity(model) == structure
    same_state = state_sha256(model) == state
    passed = bool(np.isfinite(actual).all() and math.isfinite(delta) and delta <= PARITY
                  and clipped_delta <= PARITY and same_structure and same_state)
    return {"passed": passed, "raw_max_abs_delta": delta, "nonnegative_max_abs_delta": clipped_delta,
            "identical_complexity": same_structure, "identical_state_digest": same_state, "tolerance": PARITY}


def compression_trial(model, name, original, path, level, sample, expected, complexity, state):
    started = perf_counter()
    joblib.dump(model, path, compress=0 if level == 0 else ("zlib", level))
    elapsed = perf_counter() - started
    candidate = joblib.load(path)
    parity = parity_check(candidate, name, original, sample, expected, complexity, state)
    if not parity["passed"]:
        raise ValueError(f"Lossless parity failed at level {level}: {parity}")
    timing = {"single": b.latency(candidate, sample.iloc[:1], 100),
              "batch": b.latency(candidate, sample.iloc[:1000], 10)}
    del candidate
    return {"model": name, "level": level, "serialization": "uncompressed" if level == 0 else f"zlib:{level}",
            "serialization_seconds": elapsed, "file_size_bytes": path.stat().st_size, "sha256": p.digest(path),
            "parity": parity, "timing": {**timing, **load_repeated(path)}, "status": "passed"}


def with_size_comparison(row, base_size):
    size = row["file_size_bytes"]
    return {**row, "file_size_mib": size / MIB, "size_reduction_pct": 100 * (1 - size / base_size),
            "compression_ratio": base_size / size}


def select_compression(results):
    eligible = [row for row in results if row["status"] == "passed" and row["parity"]["passed"]]
    if not eligible:
        raise ValueError("No serialization configuration passed lossless parity")
    tier = [r for r in eligible if r["file_size_bytes"] <= PREFERRED_SIZE]
    reason = "At most 10 MiB"
    if not tier:
        tier = [r for r in eligible if r["file_size_bytes"] < GITHUB_LIMIT]
        reason = "Below GitHub's 100 MiB cap, above the 10 MiB preference"
    if not tier:
        tier = eligible
        reason = "No configuration meets either file-size threshold"
    first, *remaining = sorted(tier, key=lambda row: row["level"])
    chosen = first
    comparisons = []
    for row in remaining:
        savings = 1 - row["file_size_bytes"] / chosen["file_size_bytes"]
        previous = chosen["timing"]["reload_median_ms"]
        difference = row["timing"]["reload_median_ms"] - previous
        threshold = max(5, .10 * previous)
        # Faster reload is a benefit when it does not trade away a material size gain.
        accept = ((savings >= .05 and difference <= threshold) or savings >= .10
                  or (difference < -threshold and savings > -.05))
        comparisons.append({"level": row["level"], "compared_to": chosen["level"],
                            "size_savings_fraction": savings, "reload_change_ms": difference,
                            "material_reload_change_ms": threshold, "preferred": accept})
        if accept:
            chosen = row
    return chosen, {"size_tier": reason, "comparisons": comparisons, "selected_level": chosen["level"]}


def optimize_model(model, name, original, sample):
    FINAL.mkdir(parents=True, exist_ok=True)
    expected = model.predict(sample)
    structure = b.complexity(model)
    state = state_sha256(model)
    rows = []
    output = FINAL / f"{name}_final.joblib"
    with tempfile.TemporaryDirectory(prefix=".compression-", dir=FINAL) as folder:
        paths = {level: Path(folder) / f"level-{level}.joblib" for level in LEVELS}
        for level, path in paths.items():
            print(f"Benchmarking {name} level {level}", flush=True)
            try:
                trial = compression_trial(model, name, original, path, level, sample, expected, structure, state)
                rows.append(trial)
            except (OSError, ValueError, RuntimeError, TypeError) as exc:
                rows.append({"model": name, "level": level, "serialization": f"zlib:{level}" if level else "uncompressed",
                             "status": "failed", "error": str(exc)})
        base_size = next((r["file_size_bytes"] for r in rows if r["level"] == 0 and r["status"] == "passed"),
                         original["file_size_bytes"])
        rows = [with_size_comparison(row, base_size) if row["status"] == "passed" else row for row in rows]
        chosen, selection = select_compression(rows)
        source = paths[chosen["level"]]
        if p.digest(source) != chosen["sha256"]:
            raise ValueError("Selected compression file changed")
        os.replace(source, output)
    if p.digest(output) != chosen["sha256"]:
        raise ValueError("Published compression file checksum differs")
    result = {
        **p.file_details(output, output), "candidate_id": original["candidate_id"],
        "source_sha256": original["sha256"], "source_size_bytes": original["file_size_bytes"],
        "class": original["class"], "hyperparameters": original["hyperparameters"], "structure": structure,
        "fitted_state_sha256": state, "compression_level": chosen["level"], "serialization": chosen["serialization"],
        "parity": chosen["parity"], "benchmark": chosen["timing"],
        "source_to_final_compression_ratio": original["file_size_bytes"] / chosen["file_size_bytes"],
    }
    return result, rows, selection


def holdout_records(preprocessing):
    records = {}
    for name, (_, _, count) in SCOPE.items():
        path = b.split.SPLITS / f"{name}.csv"
        details = p.file_details(path, path)  # Hash bytes only. Never parse before freeze.
        if details != preprocessing["outputs"][path.name]:
            raise ValueError(f"Holdout identity differs from preprocessing: {name}")
        records[name] = {**details, "observations": count}
    return records


def verify_freeze(expected_sha):
    if not expected_sha or not FREEZE.is_file() or p.digest(FREEZE) != expected_sha:
        raise ValueError("No verified freeze checkpoint or freeze manifest checksum changed")
    manifest = read_json(FREEZE)
    required = {"frozen_at_utc", "artifacts", "roles", "owner_decision", "policy", "criteria", "features", "units",
                "target", "target_definition", "development", "holdouts", "environment", "source_attribution",
                "phase_3b_report", "compression_policy", "parity_sample", "chronology"}
    if not required <= manifest.keys():
        raise ValueError(f"Freeze manifest missing fields: {sorted(required - manifest.keys())}")
    if (manifest["policy"] != POLICY or manifest["criteria"] != CRITERIA or manifest["roles"] != ROLES
            or tuple(manifest["features"]) != p.FEATURES or manifest["units"] != b.UNITS or manifest["target"] != p.TARGET
            or manifest["compression_policy"] != COMPRESSION_POLICY or manifest["parity_sample"]["observations"] < 1000):
        raise ValueError("Frozen policy, criteria, roles or feature contract differ")
    if set(manifest["artifacts"]) != set(EXPECTED) or set(manifest["holdouts"]) != set(SCOPE):
        raise ValueError("Frozen artifact or holdout roster differs")
    for name, item in manifest["artifacts"].items():
        path = FINAL / f"{name}_final.joblib"
        if (item["candidate_id"] != EXPECTED[name][0] or not item["parity"]["passed"]
                or item["path"] != path.relative_to(p.ROOT).as_posix()
                or path.stat().st_size != item["file_size_bytes"] or p.digest(path) != item["sha256"]):
            raise ValueError(f"Frozen artifact checksum or identity mismatch: {name}")
    return manifest


def verify_holdout_frame(frame, name, expected_counts):
    if tuple(frame.columns) != p.PREPARED_COLUMNS:
        raise ValueError("Unexpected independent test schema or feature order")
    if frame.isna().any().any() or not np.isfinite(frame[[*p.FEATURES, p.TARGET]].to_numpy()).all():
        raise ValueError("Missing or nonfinite independent test values")
    if frame.duplicated(list(p.KEY)).any():
        raise ValueError("Duplicate holdout observation keys")
    if not frame[p.KEY[1]].str.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:00:00Z").all():
        raise ValueError("Noncanonical UTC start in holdout")
    dates = pd.to_datetime(frame[p.KEY[1]], utc=True)
    locations, years, _ = SCOPE[name]
    if not set(frame.location_id) <= locations or not set(dates.dt.year) <= set(years):
        raise ValueError("Unauthorized holdout location or UTC year")
    if frame.groupby([frame.location_id, dates.dt.year]).size().to_dict() != expected_counts:
        raise ValueError("Holdout counts differ from expected location-year coverage")
    if ((frame[p.TARGET] < 0).any() or (frame.Temperature <= -273.15).any()
            or not frame.Pressure.between(0, 120, inclusive="right").all()
            or not frame.Humidity.between(0, 100).all() or (frame.Speed < 0).any()
            or not (frame.DaylightPosition.eq(-1) | frame.DaylightPosition.between(0, 1)).all()
            or (frame[list(p.FEATURES[4:8])].abs() > 1 + 1e-12).any().any()):
        raise ValueError("Physical checks failed on independent test values")
    return dates


def load_holdout(name, checkpoint):
    if name not in SCOPE:
        raise ValueError(f"Unapproved holdout: {name}")
    manifest = verify_freeze(checkpoint["freeze_manifest_sha256"])
    if checkpoint.get("freeze_verified_at_utc") is None:
        raise ValueError("Freeze verification has not been recorded")
    path = b.split.SPLITS / f"{name}.csv"
    item = manifest["holdouts"][name]
    if item["path"] != path.relative_to(p.ROOT).as_posix():
        raise ValueError("Frozen holdout path differs")
    payload = path.read_bytes()
    if len(payload) != item["file_size_bytes"] or p.acquisition.sha256(payload) != item["sha256"]:
        raise ValueError(f"Holdout checksum changed: {name}")
    checkpoint["access_events"].append({"partition": name, "event": "observation_parse_started", "utc": now()})
    tuning.save_json(REPORT, checkpoint)  # Persist exposure before calling the parser.
    frame = pd.read_csv(io.BytesIO(payload))
    locations, years, count = SCOPE[name]
    counts = {(city, year): p.acquisition.expected_hours(year) for city in locations for year in years}
    dates = verify_holdout_frame(frame, name, counts)
    if len(frame) != count or item["observations"] != count:
        raise ValueError("Unexpected total holdout observation count")
    checkpoint["access_events"].append({"partition": name, "event": "observation_integrity_verified", "utc": now()})
    tuning.save_json(REPORT, checkpoint)
    return frame, dates, {**item, "location_year_counts": {f"{city}/{year}": n for (city, year), n in sorted(counts.items())}}


def local_groups(frame, dates, zones):
    reset_tzpath(())
    ZoneInfo.clear_cache()
    months = np.empty(len(frame), dtype="U7")
    seasons = np.empty(len(frame), dtype="U9")
    for city in sorted(set(frame.location_id)):
        mask = frame.location_id.eq(city).to_numpy()
        local = (dates[mask] + pd.Timedelta(minutes=30)).dt.tz_convert(ZoneInfo(zones[city]))
        months[mask] = local.dt.strftime("%Y-%m")
        labels = ("summer", "autumn", "winter", "spring") if city in b.SOUTHERN else (
            "winter", "spring", "summer", "autumn")
        seasons[mask] = np.asarray(labels)[(local.dt.month.to_numpy() % 12) // 3]
    return months, seasons


def gates(overall, daylight_mae, partition):
    limits = REVIEW[partition]
    values = {"mae_max": overall["mae"], "rmse_max": overall["rmse"], "r2_min": overall["r2"],
              "abs_mbe_max": abs(overall["mbe"]) if overall["mbe"] is not None else None,
              "daylight_mae_max": daylight_mae}
    checks = {key: {"value": values[key], "limit": limit,
                    "passed": values[key] is not None and (values[key] >= limit if key == "r2_min" else values[key] <= limit)}
              for key, limit in limits.items()}
    return {"passed": all(row["passed"] for row in checks.values()), "checks": checks}


def group_years(actual, prediction, years, locations, partition):
    groups = {}
    for year in sorted(set(years)):
        mask = years == year
        groups[f"all/{year}"] = b.metrics(actual[mask], prediction[mask])
        if partition == "geographical_test":
            for city in sorted(set(locations)):
                local = mask & (locations == city)
                groups[f"{city}/{year}"] = b.metrics(actual[local], prediction[local])
    return groups


def evaluate_holdout(model, data, partition):
    frame, dates, months, seasons = data
    x = frame[list(p.FEATURES)]
    started = perf_counter()
    raw = model.predict(x)
    seconds = perf_counter() - started
    actual = frame[p.TARGET].to_numpy()
    result = b.evaluate(actual, raw, frame.DaylightPosition.to_numpy())
    clipped = np.maximum(0, raw)
    if not np.isfinite(raw).all() or (clipped < 0).any():
        raise ValueError("Hard prediction integrity gate failed")
    grouped = b.grouped_metrics(frame, actual, raw, months, seasons)
    locations = frame.location_id.to_numpy()
    years = dates.dt.year.to_numpy()
    for policy, group in grouped.items():
        values = raw if policy == "raw" else clipped
        group["utc_year"] = group_years(actual, values, years, locations, partition)
        for city, metrics in group["location"].items():
            metrics["negative_raw_predictions"] = int(((locations == city) & (raw < 0)).sum())
    location_checks = {city: gates(metrics, metrics["midpoint_daylight_mae"], partition)
                       for city, metrics in grouped["nonnegative"]["location"].items()}
    primary = result["nonnegative"]
    pooled = gates(primary["overall"], primary["subsets"]["midpoint_daylight"]["mae"], partition)
    # Largest errors are inspected descriptively using observed GHI and midpoint daylight.
    order = np.argsort(np.abs(clipped - actual), kind="stable")[-5:][::-1]
    extremes = [{"location": locations[i], "utc_start": frame.iloc[i][p.KEY[1]],
                 "actual": float(actual[i]), "prediction": float(clipped[i]),
                 "error": float(clipped[i] - actual[i]), "daylight_position": float(frame.DaylightPosition.iloc[i])}
                for i in order]
    return {
        **result, "hard_prediction_gates_passed": True, "grouped": grouped, "pooled_review": pooled,
        "location_review": location_checks, "prediction_seconds": seconds,
        "final_prediction_diagnostics": {
            "minimum": float(clipped.min()), "maximum": float(clipped.max()), "mean": float(clipped.mean()),
            "zero": int((clipped == 0).sum()), "positive": int((clipped > 0).sum()),
            "negative_raw_fraction": result["prediction_diagnostics"]["negative"] / len(raw),
            "mbe_change_from_clipping": primary["overall"]["mbe"] - result["raw"]["overall"]["mbe"],
        },
        "largest_clipped_errors": extremes,
    }


def generalization(validation, test):
    old = validation["validation"]["nonnegative"]["overall"]
    new = test["nonnegative"]["overall"]
    vals = {key: {"validation": old[key], "test": new[key], "difference": new[key] - old[key]}
            for key in ("mae", "rmse", "r2", "mbe")}
    vals["mae"]["relative_pct"] = (new["mae"] / old["mae"] - 1) * 100
    vals["daylight_mae"] = {
        "validation": validation["selection_metrics"]["daylight_mae"],
        "test": test["nonnegative"]["subsets"]["midpoint_daylight"]["mae"],
    }
    vals["daylight_mae"]["difference"] = vals["daylight_mae"]["test"] - vals["daylight_mae"]["validation"]
    vals["location_mae_std"] = {
        "validation": validation["selection_metrics"]["location_std_mae"],
        "test": test["grouped"]["nonnegative"]["location_summary"]["population_std_mae"],
    }
    return vals


def deployment_assessment(artifacts):
    package_names = (
        "Flask", "Werkzeug", "Jinja2", "MarkupSafe", "click", "itsdangerous", "blinker",
        "joblib", "numpy", "pandas", "scikit-learn", "scipy", "threadpoolctl", "narwhals",
        "python-dateutil", "six", "requests", "urllib3", "idna", "charset-normalizer", "certifi",
        "astral", "tzdata",
    )
    paths = set()
    package_sizes = {}
    for name in package_names:
        package = distribution(name)
        files = [package.locate_file(file).resolve() for file in package.files or ()]
        sizes = {path: path.stat().st_size for path in files if path.is_file()}
        package_sizes[name] = sum(sizes.values()) if sizes else "unrecorded"
        paths.update(sizes)
    local_dependency_bytes = sum(path.stat().st_size for path in paths)
    app_files = [p.ROOT / "app.py", p.ROOT / "requirements.txt", *sorted((p.ROOT / "src").glob("*.py"))]
    for directory in ("static", "templates"):
        app_files.extend(path for path in (p.ROOT / directory).rglob("*") if path.is_file())
    app_bytes = sum(path.stat().st_size for path in app_files)
    preferred_bytes = artifacts[HGB]["file_size_bytes"]
    return {
        "official_sources": SOURCES,
        "github_regular_file_limit_bytes": GITHUB_LIMIT,
        "github_file_size_eligible": {name: item["file_size_bytes"] <= GITHUB_LIMIT for name, item in artifacts.items()},
        "vercel_documented_python_bundle_limit": "500 MB uncompressed",
        "vercel_documents_python_3_12_and_flask": True,
        "vercel_compatibility": "UNVERIFIED",
        "local_installed_windows_dependency_bytes": local_dependency_bytes,
        "local_installed_package_bytes": package_sizes, "application_and_asset_bytes": app_bytes,
        "illustrative_local_components_with_preferred_model_bytes": local_dependency_bytes + app_bytes + preferred_bytes,
        "estimate_scope": "Windows installed files, Flask source, templates, static assets and preferred model only. "
                          "Not a measured Linux function bundle or a cold-start estimate.",
        "exclude_from_inference_bundle": ["raw, processed and split datasets", "training and evaluation scripts, tests and reports",
                                          "baseline, tuned and comparator artifacts", "legacy artifacts after retirement is approved"],
        "required_future_checks": ["Linux wheel resolution and matching model-library versions",
                                   "actual bundle size, loaded memory and hosted cold-start latency",
                                   "hourly input alignment, metric unit adapter and live solar-feature parity"],
    }


def write_outputs(report, manifest):
    groups = {"location": "location_metrics.csv", "local_month": "monthly_metrics.csv",
              "utc_year": "yearly_metrics.csv", "season": "seasonal_metrics.csv",
              "irradiance_range": "irradiance_range_metrics.csv"}
    details = {key: [] for key in groups}
    rows = []
    for model, partitions in report["evaluations"].items():
        role = "preferred_deployment" if model == HGB else "accuracy_comparator"
        artifact = manifest["artifacts"][model]
        for partition, evaluation in partitions.items():
            prefix = {"model": model, "candidate_id": artifact["candidate_id"], "role": role, "partition": partition}
            timing = report["frozen_benchmarks"][model]
            row = {
                **prefix, "observations": evaluation["raw"]["overall"]["observations"],
                "artifact_bytes": artifact["file_size_bytes"], "reload_median_ms": timing["reload_median_ms"],
                "single_median_ms": timing["single"]["median_ms"], "single_p95_ms": timing["single"]["p95_ms"],
                "negative_raw_predictions": evaluation["prediction_diagnostics"]["negative"],
                "pooled_gate_passed": evaluation["pooled_review"]["passed"],
                "hard_integrity_passed": evaluation["hard_prediction_gates_passed"],
                "failed_locations": ", ".join(city for city, gate in evaluation["location_review"].items() if not gate["passed"]),
            }
            for policy in ("raw", "nonnegative"):
                row.update({f"{policy}_{key}": value for key, value in evaluation[policy]["overall"].items()})
                for key in ("positive_irradiance", "zero_irradiance", "midpoint_daylight", "midpoint_outside_daylight"):
                    row[f"{policy}_{key}_mae"] = evaluation[policy]["subsets"][key]["mae"]
                for group in details:
                    for label, metrics in evaluation["grouped"][policy][group].items():
                        entry = {**prefix, "policy": policy, group: label, **metrics}
                        if group == "location":
                            entry["review_passed"] = evaluation["location_review"][label]["passed"]
                            entry["unseen_location"] = partition == "geographical_test"
                        if group == "utc_year":
                            entry["location"], entry["year"] = label.rsplit("/", 1)
                        details[group].append(entry)
            rows.append(row)
    tuning.save_csv(REPORTS / "final_model_comparison.csv", rows)
    for group, name in groups.items():
        tuning.save_csv(REPORTS / name, details[group])
    compression = []
    for row in report["compression_trials"]:
        timing = row.get("timing", {})
        compression.append({**{key: val for key, val in row.items() if key not in ("parity", "timing")},
                            **row.get("parity", {}), "reload_median_ms": timing.get("reload_median_ms"),
                            "reload_repetitions": timing.get("reload_repetitions"),
                            "single_median_ms": timing.get("single", {}).get("median_ms"),
                            "selected": manifest["artifacts"][row["model"]]["compression_level"] == row["level"]})
    tuning.save_csv(REPORTS / "compression_trials.csv", compression)
    metadata = {
        "schema_version": 1, "roles": manifest["roles"], "artifacts": manifest["artifacts"],
        "features": manifest["features"], "units": manifest["units"], "target": manifest["target"],
        "target_unit": "W/m²", "target_definition": manifest["target_definition"],
        "hourly_interval": "NASA POWER start in UTC. Duration one elapsed hour. Features represent civil midpoint.",
        "sun_events": "Astral at requested coordinates and zero metres, full events retained, minute-truncated features",
        "prediction_policy": manifest["policy"], "criteria": manifest["criteria"],
        "development": manifest["development"], "holdouts": report["holdout_verification"],
        "independent_results": {name: {part: {"raw": item["raw"]["overall"], "nonnegative": item["nonnegative"]["overall"],
                                             "review": item["pooled_review"], "location_review": item["location_review"]}
                                       for part, item in results.items()} for name, results in report["evaluations"].items()},
        "versions": {"python": manifest["environment"]["python"], **manifest["environment"]["versions"]},
        "source_attribution": manifest["source_attribution"], "limitations": report["limitations"],
        "freeze_manifest": p.file_details(FREEZE, FREEZE),
    }
    tuning.save_json(FINAL / "model_metadata.json", metadata)
    write_card(report, manifest)


def write_card(report, manifest):
    lines = []
    locations = []
    for name, results in report["evaluations"].items():
        for partition, metrics in results.items():
            overall = metrics["nonnegative"]["overall"]
            lines.append(f"| {name} | {partition} | {overall['mae']:.3f} | {overall['rmse']:.3f} | "
                         f"{overall['r2']:.5f} | {overall['mbe']:+.3f} | "
                         f"{'PASS' if metrics['pooled_review']['passed'] else 'FAIL'} |")
            for city, gate in metrics["location_review"].items():
                if partition == "geographical_test" or not gate["passed"]:
                    row = metrics["grouped"]["nonnegative"]["location"][city]
                    failed = ", ".join(key for key, check in gate["checks"].items() if not check["passed"])
                    locations.append(f"- {name}, {city}, {partition} — MAE {row['mae']:.3f} W/m². "
                                     f"{'Failed checks ' + failed if failed else 'Passed all site checks'}.")
    artifacts = [f"- `{Path(item['path']).name}` — {item['file_size_bytes'] / MIB:.3f} MiB, "
                 f"{item['serialization']}, SHA-256 `{item['sha256']}`." for item in manifest["artifacts"].values()]
    features = ", ".join(f"`{key}` ({val})" for key, val in b.UNITS.items())
    versions = ", ".join(f"{key} {value}" for key, value in manifest["environment"]["versions"].items())
    text = fr"""# NASA POWER frozen model card

The frozen estimators predict **hourly mean global horizontal irradiance (GHI) in W/m²**.
They support research and comparison of approximate solar conditions using the supplied
weather and representative hourly clock. They do not measure instantaneous irradiance,
estimate panel efficiency or photovoltaic production, guarantee installation feasibility,
or establish a verified forecast.

## Roles and training

The owner approved Histogram Gradient Boosting `hgb_s1_05` as the preferred deployment
candidate and Random Forest `rf_s1_06` as the accuracy comparator before either holdout
was opened. Phase 3B's Random Forest preference under the 0.5 W/m² rule remains in the
original report. Phase 3C did not change either fitted estimator.

The boosting model has 200 iterations and up to 63 leaves per tree. The forest has 100
trees and a configured depth of 20. Both use the full 210,432 NASA POWER training rows
from eight development sites in UTC 2020–2022. Selection in Phase 3B used 70,080 rows
at the same sites in UTC 2023, with no refit on validation.

NASA Langley Research Center POWER provides hourly gridded data from CERES SYN1deg
and NASA GMAO MERRA-2. POWER data are listed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[POWER registry](https://registry.opendata.aws/nasa-power/) ·
[Project attribution](../../../data/nasa_power/ATTRIBUTION.md) ·
[Acquisition manifest](../../../data/nasa_power/metadata/acquisition_manifest.json)

## Inputs and policy

Ordered features are {features}. The four measurement features use metric
units. Wind components encode degrees clockwise from north, using wind origin.
Time components encode the IANA civil midpoint of the UTC hour.
Astral calculates apparent sunrise and sunset at the requested coordinates at zero
metres of nominal observer elevation. Minute-truncated events define the fractional
daylight feature, with −1 outside the event window.

The frozen policy is `{manifest["policy"]}`. The model can return positive GHI outside
midpoint daylight, including transition hours that overlap sunrise or sunset.

## Independent results

Temporal evaluation covers 70,272 UTC 2024 rows at the eight development sites.
Geographical evaluation covers 87,696 rows in London and Singapore across UTC 2020–2024.
Only the geographical 2024 subset combines unseen locations with an unseen UTC year.

| Model | Partition | MAE | RMSE | R² | MBE | Pooled review |
|---|---|---:|---:|---:|---:|---|
{chr(10).join(lines)}

{chr(10).join(locations)}

Integration readiness is **{report["assessment"]["application_integration"]}**.
The holdouts represent gridded NASA POWER data at sampled sites. They do not establish
worldwide skill, ground-sensor accuracy, live-weather compatibility or causal
explanations of site differences. Future use requires verified metric adapters,
sampling and solar-event alignment, and hosted bundle and cold-start checks.
NASA does not endorse this application. This card assigns no new model license.

## Artifacts and reproduction

Compression is lossless Joblib serialization. Learned tree-state digests and
development prediction parity were checked before freezing. Load only artifacts
from a trusted source after verifying their expected SHA-256.

{chr(10).join(artifacts)}

Environment Python {manifest["environment"]["python"]}, {versions}.

```powershell
.\.venv\Scripts\python.exe -B -u scripts/finalize_nasa_power_models.py --freeze-only
.\.venv\Scripts\python.exe -B -u scripts/finalize_nasa_power_models.py
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

[Freeze manifest](freeze_manifest.json) · [Model metadata](model_metadata.json) ·
[Independent evaluation report](../../../reports/nasa_power/phase_3c/final_evaluation_report.json)
"""
    p.acquisition.atomic_write(FINAL / "MODEL_CARD.md", text.encode("utf-8"))


def create_freeze(env):
    if FREEZE.exists() or REPORT.exists():
        raise ValueError("Refusing to replace an existing Phase 3C checkpoint")
    phase3b = read_json(tuning.REPORT)
    if phase3b["status"] != "complete":
        raise ValueError("Phase 3B candidate selection is incomplete")
    development, integrity, attribution = tuning.development()
    if env["versions"]["astral"] != "3.2" or env["versions"]["tzdata"] != integrity["tzdata"]:
        raise ValueError("Astral or timezone data version differs from the preprocessing contract")
    validation = development["validation"]
    sample, sample_details = development_samples(validation)
    holdouts = holdout_records(read_json(p.REPORT))
    artifacts, compression, choices, sources = {}, [], {}, {}
    # Verify both originals while the holdout contents are still sealed.
    for name in EXPECTED:
        model, item = tuned_record(phase3b, name, integrity, env)
        sources[name] = item
        del model
    env["forest_workers"] = sources[RF]["hyperparameters"]["n_jobs"]
    env["worker_decision"] = "Preserved frozen estimator setting"
    for name in EXPECTED:
        model, item = tuned_record(phase3b, name, integrity, env)
        artifacts[name], rows, choices[name] = optimize_model(model, name, item, sample)
        compression.extend(rows)
        del model
    manifest = {
        "schema_version": 1, "frozen_at_utc": now(), "roles": ROLES,
        "owner_decision": "Option A approved before independent testing. Histogram Gradient Boosting is preferred "
                          "for deployment and Random Forest is the accuracy comparator. Phase 3B report is preserved.",
        "phase_3b_report": p.file_details(tuning.REPORT, tuning.REPORT), "artifacts": artifacts,
        "compression_policy": COMPRESSION_POLICY, "policy": POLICY, "criteria": CRITERIA, "features": p.FEATURES,
        "units": b.UNITS, "target": p.TARGET, "target_definition": "Hourly mean global horizontal irradiance in W/m²",
        "development": {"train": integrity["train"], "validation": integrity["validation"]},
        "holdouts": holdouts, "parity_sample": sample_details, "environment": env, "source_attribution": attribution,
        "chronology": "Development-only compression and artifact verification completed before holdout parsing.",
    }
    manifest_bytes = encode_json(manifest)
    report = {"status": "freeze_pending_verification", "freeze_manifest_sha256": p.acquisition.sha256(manifest_bytes),
              "access_events": [], "environment": env, "tuned_artifact_verification": sources,
              "compression_trials": compression, "compression_selections": choices,
              "development_verification": integrity, "source_attribution": attribution}
    # Anchor the manifest digest on disk before publishing the immutable manifest.
    tuning.save_json(REPORT, report)
    p.acquisition.atomic_write(FREEZE, manifest_bytes)
    verify_freeze(report["freeze_manifest_sha256"])
    report["freeze_verified_at_utc"] = now()
    report["status"] = "frozen"
    tuning.save_json(REPORT, report)
    print(f"Freeze verified before holdout access: {report['freeze_manifest_sha256']}", flush=True)
    return report


def run_evaluation(report, manifest):
    if report["access_events"]:
        report.setdefault("resumed_at_utc", []).append(now())
    if report.get("freeze_verified_at_utc") is None:
        report["freeze_verified_at_utc"] = now()
    report["status"] = "evaluating"
    tuning.save_json(REPORT, report)
    phase3b_file = manifest["phase_3b_report"]
    if p.file_details(tuning.REPORT, tuning.REPORT) != phase3b_file:
        raise ValueError("The Phase 3B reference report changed")
    phase3b = read_json(tuning.REPORT)
    if p.digest(p.MANIFEST) != report["development_verification"]["manifest_sha256"]:
        raise ValueError("Acquisition manifest changed after freezing")
    acquisition = read_json(p.MANIFEST)
    zones = {item["location"]: item["iana_timezone"] for item in acquisition["downloads"].values()}
    if "frozen_benchmarks" not in report:
        development, inputs, _ = tuning.development()
        sample, sample_info = development_samples(development["validation"])
        if (sample_info != manifest["parity_sample"] or
                any(inputs[key] != manifest["development"][key] for key in b.DATASETS)):
            raise ValueError("Frozen development sample or input identity changed")
        report["frozen_benchmarks"] = {}
        for name, entry in manifest["artifacts"].items():
            path = p.ROOT / entry["path"]
            model, _ = tuning.verified_load(path, entry)
            check_estimator(model, name, entry["hyperparameters"])
            report["frozen_benchmarks"][name] = {
                "file_size_bytes": entry["file_size_bytes"],
                "compression_ratio": entry["source_to_final_compression_ratio"],
                "single": b.latency(model, sample.iloc[:1], 100),
                "batch": b.latency(model, sample.iloc[:1000], 10),
                **load_repeated(path),
            }
            del model
        del development, sample
        tuning.save_json(REPORT, report)
    verified_datasets = {}
    data = {}
    for name in SCOPE:
        print(f"Verifying independent {name} after freeze", flush=True)
        frame, dates, details = load_holdout(name, report)
        data[name] = (frame, dates, *local_groups(frame, dates, zones))
        verified_datasets[name] = details
    evaluations, comparisons, engineering = {}, {}, {}
    for name, entry in manifest["artifacts"].items():
        verify_freeze(report["freeze_manifest_sha256"])
        model, _ = tuning.verified_load(p.ROOT / entry["path"], entry)
        check_estimator(model, name, entry["hyperparameters"])
        if state_sha256(model) != entry["fitted_state_sha256"] or b.complexity(model) != entry["structure"]:
            raise ValueError(f"Frozen fitted state differs: {name}")
        evaluations[name] = {part: evaluate_holdout(model, scope, part) for part, scope in data.items()}
        comparisons[name] = {part: generalization(phase3b["trials"][entry["candidate_id"]], result)
                             for part, result in evaluations[name].items()}
        times = report["frozen_benchmarks"][name]
        actual = {"size_mib": entry["file_size_bytes"] / MIB, "reload_median_ms": times["reload_median_ms"],
                  "single_median_ms": times["single"]["median_ms"], "single_p95_ms": times["single"]["p95_ms"]}
        engineering[name] = {key: {"value": actual[key], "limit": limit, "passed": actual[key] <= limit}
                             for key, limit in ENGINEERING.items()}
        del model
    preferred = evaluations[HGB]
    scientific_ready = all(test["pooled_review"]["passed"] and all(check["passed"] for check in test["location_review"].values())
                           for test in preferred.values())
    report.update({
        "holdout_verification": verified_datasets, "evaluations": evaluations,
        "validation_to_test": comparisons, "engineering": engineering,
        "assessment": {"preferred_scientific_review": "PASS" if scientific_ready else "FAIL",
                       "application_integration": "PASS WITH CONDITIONS" if scientific_ready else "FAIL",
                       "preferred_engineering": "PASS" if all(c["passed"] for c in engineering[HGB].values()) else "PASS WITH CONDITIONS",
                       "github_file_size": "PASS" if all(item["file_size_bytes"] <= GITHUB_LIMIT for item in manifest["artifacts"].values()) else "FAIL",
                       "vercel": "UNVERIFIED", "phase_3c": "PASS WITH CONDITIONS"},
        "deployment": deployment_assessment(manifest["artifacts"]),
        "limitations": ["Evaluation covers gridded NASA POWER hourly data at sampled sites.",
                        "Temporal testing reuses sites. Geographical testing includes development years except its 2024 subset.",
                        "Descriptive errors do not establish causes such as climate shifts or overfitting.",
                        "Open-Meteo runtime, NSRDB alignment and actual hosting remain unverified.",
                        "Future tuning on these findings requires a new independent evaluation strategy."],
    })
    write_outputs(report, manifest)
    verify_freeze(report["freeze_manifest_sha256"])
    report["artifacts_unchanged_after_evaluation"] = True
    report["output_checksums"] = {item.name: p.file_details(item, item)
                                  for item in sorted([*FINAL.glob("*"), *REPORTS.glob("*.csv")]) if item.is_file()}
    report["status"] = "complete"
    report["completed_at_utc"] = now()
    tuning.save_json(REPORT, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-only", action="store_true", help="Verify optimization and freeze without parsing holdouts")
    args = parser.parse_args()
    initial_environment = environment() if not FREEZE.exists() and not REPORT.exists() else None
    with threadpool_limits(limits=1):
        if FREEZE.is_file() and REPORT.is_file():
            report = read_json(REPORT)
            manifest = verify_freeze(report.get("freeze_manifest_sha256"))
            frozen_environment = manifest["environment"]
            if (frozen_environment["python"] != sys.version.split()[0] or
                    any(version(name) != frozen for name, frozen in frozen_environment["versions"].items())):
                raise ValueError("Execution environment differs from the frozen dependency versions")
            if report["status"] == "complete":
                for entry in report["output_checksums"].values():
                    path = p.ROOT / entry["path"]
                    if p.file_details(path, path) != entry:
                        raise ValueError(f"Completed output has changed: {path.name}")
                print("Verified completed checkpoint. No holdout reopened.", flush=True)
                return
            if report.get("freeze_verified_at_utc") is None:
                report["freeze_verified_at_utc"] = now()
                report["status"] = "frozen"
                tuning.save_json(REPORT, report)
        elif FREEZE.exists() or REPORT.exists():
            raise ValueError("Incomplete or missing freeze anchor. No holdout read and no model replaced.")
        else:
            report = create_freeze(initial_environment)
            manifest = verify_freeze(report["freeze_manifest_sha256"])
        if not args.freeze_only:
            run_evaluation(report, manifest)
            print("Independent evaluation complete. Frozen artifacts verified unchanged.", flush=True)


if __name__ == "__main__":
    main()
