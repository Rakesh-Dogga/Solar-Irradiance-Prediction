"""Run the bounded Phase 3B search on verified NASA POWER development splits."""

import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from threadpoolctl import threadpool_info, threadpool_limits

if __package__:
    from . import train_nasa_power_baselines as baseline
else:
    import train_nasa_power_baselines as baseline


prep = baseline.prep
REPORTS = prep.ROOT / "reports/nasa_power/phase_3b"
MODELS = prep.ROOT / "models/nasa_power/tuned"
PLAN = REPORTS / "search_plan.json"
REPORT = REPORTS / "tuning_report.json"
RF = "random_forest"
HGB = "hist_gradient_boosting"
ALIASES = {RF: "rf", HGB: "hgb"}
SPACES = {
    RF: {"n_estimators": [50, 100, 150], "max_depth": [12, 16, 20],
         "min_samples_leaf": [5, 10, 20, 40], "min_samples_split": [2, 10, 20],
         "max_features": [0.7, 1.0], "max_samples": [0.7, 0.85, None]},
    HGB: {"max_iter": [100, 200, 300, 400], "learning_rate": [0.03, 0.05, 0.1],
          "max_leaf_nodes": [15, 31, 63], "max_depth": [None, 6, 10],
          "min_samples_leaf": [10, 20, 40, 80], "l2_regularization": [0.0, 0.1, 1.0, 5.0]},
}
FIXED = {RF: {"criterion": "squared_error", "bootstrap": True, "random_state": 42},
         HGB: {"loss": "squared_error", "early_stopping": False, "random_state": 42}}
STAGE_CAP = {RF: {1: 6, 2: 4}, HGB: {1: 8, 2: 6}}
EXPLORATION = {
    RF: [
        (50, 12, 20, 2, 0.7, 0.7), (50, 16, 10, 2, 1.0, 0.85),
        (100, 12, 10, 2, 1.0, None), (50, 16, 20, 2, 0.7, 0.85),
        (50, 12, 40, 2, 1.0, 0.85), (100, 20, 5, 10, 0.7, 0.85),
    ],
    HGB: [
        (100, 0.1, 15, 6, 40, 0.1), (200, 0.05, 31, 6, 20, 0.1),
        (300, 0.05, 31, None, 20, 0.0), (400, 0.03, 31, 10, 40, 1.0),
        (200, 0.1, 63, 10, 20, 0.1), (300, 0.05, 63, None, 10, 0.1),
        (200, 0.1, 31, None, 80, 5.0), (100, 0.1, 31, None, 20, 0.0),
    ],
}
# Each candidate changes one value of a Stage 1 or baseline center.
REFINEMENT = {
    RF: [("max_depth", 16), ("max_features", 1.0), ("n_estimators", 50),
         ("max_samples", 0.7), ("min_samples_split", 20), ("min_samples_leaf", 10),
         ("n_estimators", 150), ("max_samples", None), ("min_samples_leaf", 5)],
    HGB: [("max_iter", 400), ("max_leaf_nodes", 31), ("min_samples_leaf", 20),
          ("l2_regularization", 1.0), ("learning_rate", 0.05), ("max_depth", 10),
          ("max_iter", 300), ("max_iter", 200), ("max_leaf_nodes", 63)],
}
TOLERANCE = 0.5
GUARDS = {"rmse": 2.0, "daylight_mae": 1.0, "positive_mae": 1.0, "abs_mbe": 2.0,
          "worst_location_mae": 2.5, "location_std_mae": 1.5, "mae_gap": 2.0}
PREFERRED = {"size_mib": 10.0, "single_median_ms": 10.0, "single_p95_ms": 25.0, "load_ms": 250.0}
PARITY_ATOL = 1e-10
REGISTRY = "https://registry.opendata.aws/nasa-power/"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def save_json(path, value):
    content = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=json_default)
    prep.acquisition.atomic_write(path, (content + "\n").encode("utf-8"))


def save_csv(path, rows):
    prep.acquisition.atomic_write(path, pd.DataFrame(rows).to_csv(index=False, lineterminator="\n").encode("utf-8"))


def candidate(algorithm, stage, index, parameters):
    return {"id": f"{ALIASES[algorithm]}_s{stage}_{index:02d}", "algorithm": algorithm,
            "stage": stage, "parameters": dict(parameters)}


def varying(algorithm, parameters):
    return {name: parameters[name] for name in SPACES[algorithm]}


def effective_key(algorithm, parameters):
    values = varying(algorithm, parameters)
    if algorithm == RF:
        # A node cannot split unless it can produce two leaves of the minimum size.
        values["min_samples_split"] = max(values["min_samples_split"], 2 * values["min_samples_leaf"])
    return tuple(values.values())


def stage_one():
    return [candidate(algorithm, 1, index, zip(SPACES[algorithm], values, strict=True))
            for algorithm, rows in EXPLORATION.items() for index, values in enumerate(rows, 1)]


def validate_specs(specs, baseline_params):
    keys = {name: {effective_key(name, values)} for name, values in baseline_params.items()}
    stage_counts = {}
    identifiers = set()
    for spec in specs:
        name, stage, params = (spec[key] for key in ("algorithm", "stage", "parameters"))
        if name not in SPACES or stage not in STAGE_CAP[name]:
            raise ValueError("Unsupported tuning algorithm or stage")
        if (set(params) != set(SPACES[name])
                or any(value not in SPACES[name][key] for key, value in params.items())):
            raise ValueError(f"Unsupported hyperparameters in {spec['id']}")
        key = effective_key(name, params)
        if spec["id"] in identifiers or key in keys[name]:
            raise ValueError(f"Duplicate effective configuration or identifier: {spec['id']}")
        identifiers.add(spec["id"])
        keys[name].add(key)
        where = name, stage
        stage_counts[where] = stage_counts.get(where, 0) + 1
        if stage_counts[where] > STAGE_CAP[name][stage]:
            raise ValueError(f"Stage fit budget exceeded: {where}")
    if len(specs) > 24:
        raise ValueError("Total fit budget exceeded")


def estimator(spec, workers):
    name = spec["algorithm"]
    kwargs = {**FIXED[name], **spec["parameters"]}
    if name == RF:
        return RandomForestRegressor(**kwargs, n_jobs=workers)
    return HistGradientBoostingRegressor(**kwargs)


def preferred_misses(result):
    return [key for key, cap in PREFERRED.items() if result["selection_metrics"][key] > cap]


def choose(results, references, global_best=None):
    eligible = [value for value in results if value["status"] == "completed"]
    if not eligible:
        raise ValueError("No completed eligible candidate")
    leader = min(eligible, key=lambda r: (r["selection_metrics"]["mae"], r["id"]))
    best = leader["selection_metrics"]["mae"] if global_best is None else global_best
    nearby = [r for r in eligible if r["selection_metrics"]["mae"] <= best + TOLERANCE + 1e-12]
    leader_metrics = leader["selection_metrics"]
    differences = {}
    guarded = []
    for item in nearby:
        numbers = item["selection_metrics"]
        ref = references[item["algorithm"]]["selection_metrics"]
        problems = {
            key: {"vs_mae_leader": numbers[key] - leader_metrics[key], "vs_baseline": numbers[key] - ref[key]}
            for key, cap in GUARDS.items()
            if numbers[key] > min(leader_metrics[key], ref[key]) + cap
        }
        differences[item["id"]] = problems
        if not problems:
            guarded.append(item)
    if guarded:
        selected = min(guarded, key=lambda item: (
            bool(preferred_misses(item)), item["selection_metrics"]["size_mib"],
            item["selection_metrics"]["single_median_ms"], item["selection_metrics"]["rmse"],
            item["selection_metrics"]["mae"], item["id"],
        ))
    else:
        selected = leader
    return selected, {
        "best_eligible_mae": best, "mae_leader": leader["id"], "shortlist": [r["id"] for r in nearby],
        "secondary_excesses": differences, "guarded_shortlist": [r["id"] for r in guarded],
        "fallback_to_mae_leader": not guarded,
        "selected": selected["id"], "missed_preferred_targets": preferred_misses(selected),
    }


def stage_two(name, results, baseline_ref, previous):
    completed = [r for r in results if r["status"] == "completed"]
    best, _ = choose(completed, {name: baseline_ref})
    lowest = min(completed, key=lambda r: (r["selection_metrics"]["mae"], r["id"]))
    centers = list({r["id"]: r for r in (best, lowest, baseline_ref)}.values())
    existing = {effective_key(name, baseline_ref["hyperparameters"])}
    existing.update(effective_key(name, spec["parameters"]) for spec in previous if spec["algorithm"] == name)
    selected = []
    for parameter, value in REFINEMENT[name]:
        for center in centers:
            params = varying(name, center["hyperparameters"])
            params[parameter] = value
            key = effective_key(name, params)
            if key in existing:
                continue
            existing.add(key)
            spec = candidate(name, 2, len(selected) + 1, params)
            selected.append({**spec, "refines": center["id"]})
            if len(selected) == STAGE_CAP[name][2]:
                return selected
    return selected


def development():
    report = json.loads(prep.REPORT.read_text(encoding="utf-8"))
    baseline.verify_schema(report)
    manifest = json.loads(prep.MANIFEST.read_text(encoding="utf-8"))
    manifest_sha = prep.digest(prep.MANIFEST)
    if manifest_sha != report["input_manifest_sha256"]:
        raise ValueError("Acquisition manifest no longer matches the verified preprocessing report")
    train, _, train_info = baseline.load_dataset("train", report)
    validation, stamps, val_info = baseline.load_dataset("validation", report)
    baseline.ensure_disjoint(train, validation)
    zones = {r["location"]: r["iana_timezone"] for r in manifest["downloads"].values()}
    if any(zones[city] != prep.acquisition.LOCATIONS[city][2] for city in baseline.split.DEVELOPMENT):
        raise ValueError("Development timezone metadata disagrees with acquisition records")
    months, seasons = baseline.local_groups(validation, stamps, zones)
    data = {"train": train, "validation": validation, "months": months, "seasons": seasons}
    data.update({f"x_{name}": data[name][list(prep.FEATURES)] for name in baseline.DATASETS})
    data["sample"] = data["x_validation"].iloc[np.linspace(0, len(validation) - 1, 1000, dtype=int)]
    integrity = {"train": train_info, "validation": val_info, "verified_disjoint": True,
                 "manifest_sha256": manifest_sha, "preprocessing_report_sha256": prep.digest(prep.REPORT),
                 "tzdata": report["versions"]["tzdata"], "reserved_observations_read": False,
                 "fitted_partitions": ["train"], "learned_preprocessing": "none"}
    return data, integrity, report["source_attribution"]


def diagnostics(model, data):
    result = {}
    for name in baseline.DATASETS:
        started = perf_counter()
        predictions = model.predict(data[f"x_{name}"])
        elapsed = perf_counter() - started
        frame = data[name]
        actual = frame[prep.TARGET].to_numpy()
        result[name] = baseline.evaluate(actual, predictions, frame.DaylightPosition.to_numpy())
        for policy in ("raw", "nonnegative"):
            overall = result[name][policy]["overall"]
            if policy == "nonnegative":
                result[name]["clipping"] = {
                    "affected": result[name]["prediction_diagnostics"]["negative"],
                    "affected_fraction": result[name]["prediction_diagnostics"]["negative"] / len(actual),
                    "mbe_change": overall["mbe"] - result[name]["raw"]["overall"]["mbe"],
                }
        if name == "validation":
            result["validation_groups"] = baseline.grouped_metrics(
                frame, actual, predictions, data["months"], data["seasons"])
            result["validation_prediction_seconds"] = elapsed
    result["validation_minus_training"] = {
        policy: {key: result["validation"][policy]["overall"][key] - result["train"][policy]["overall"][key]
                 for key in ("mae", "rmse", "r2", "mbe")}
        for policy in ("raw", "nonnegative")
    }
    return result


def selection_metrics(result):
    val = result["validation"]["nonnegative"]
    location = result["validation_groups"]["nonnegative"]
    times = result["measurements"]
    return {
        "mae": val["overall"]["mae"], "rmse": val["overall"]["rmse"],
        "abs_mbe": abs(val["overall"]["mbe"]), "daylight_mae": val["subsets"]["midpoint_daylight"]["mae"],
        "positive_mae": val["subsets"]["positive_irradiance"]["mae"],
        "worst_location_mae": max(item["mae"] for item in location["location"].values()),
        "location_std_mae": location["location_summary"]["population_std_mae"],
        "mae_gap": result["validation_minus_training"]["nonnegative"]["mae"],
        "size_mib": result["artifact"]["file_size_bytes"] / 1024**2,
        "load_ms": times["load_seconds"] * 1000, "single_median_ms": times["single"]["median_ms"],
        "single_p95_ms": times["single"]["p95_ms"],
    }


def verified_load(path, artifact):
    if path.stat().st_size != artifact["file_size_bytes"] or prep.digest(path) != artifact["sha256"]:
        raise ValueError(f"Size or SHA-256 mismatch: {path.name}")
    started = perf_counter()
    model = joblib.load(path)
    elapsed = perf_counter() - started
    return model, elapsed


def reconfirm_baselines(data, integrity):
    report = json.loads(baseline.REPORT.read_text(encoding="utf-8"))
    if report["status"] != "complete":
        raise ValueError("The Phase 3A report is incomplete")
    output = {}
    for name in (RF, HGB):
        record = report["results"][name]
        artifact = record["artifact"]
        path = baseline.ARTIFACTS / f"{name}.joblib"
        if (artifact["path"] != path.relative_to(prep.ROOT).as_posix()
                or artifact["training_sha256"] != integrity["train"]["sha256"]
                or artifact["validation_sha256"] != integrity["validation"]["sha256"]
                or artifact["training_observations"] != integrity["train"]["observations"]):
            raise ValueError(f"Phase 3A baseline provenance differs: {name}")
        model, load_time = verified_load(path, artifact)
        if (type(model).__name__ != artifact["class"] or model.get_params() != artifact["hyperparameters"]
                or tuple(model.feature_names_in_) != prep.FEATURES):
            raise ValueError(f"Phase 3A estimator metadata differs: {name}")
        result = diagnostics(model, data)
        for policy in ("raw", "nonnegative"):
            for key, value in result["validation"][policy]["overall"].items():
                if not np.isclose(value, record["validation"][policy]["overall"][key], atol=1e-9, rtol=0):
                    raise ValueError(f"Phase 3A validation metrics differ: {name}, {key}")
        result.update({
            "id": f"{ALIASES[name]}_baseline", "algorithm": name, "stage": 0, "status": "completed",
            "hyperparameters": model.get_params(), "complexity": baseline.complexity(model),
            "artifact": artifact, "measurements": {
                "training_seconds": record["measurements"]["training_seconds"],
                "training_time_source": "Phase 3A; baseline not refitted", "load_seconds": load_time,
                "validation_prediction_seconds": result.pop("validation_prediction_seconds"),
                "single": baseline.latency(model, data["sample"].iloc[:1], 100),
                "batch": baseline.latency(model, data["sample"], 10),
            },
        })
        result["selection_metrics"] = selection_metrics(result)
        output[name] = result
    return output


def fit_candidate(spec, data, workers, cache):
    model = estimator(spec, workers)
    training_seconds = baseline.fit_model(model, data["train"])
    if tuple(model.feature_names_in_) != prep.FEATURES:
        raise ValueError("Candidate did not preserve named feature order")
    result = diagnostics(model, data)
    artifact_path = cache / f"{spec['id']}.joblib"
    parity, benchmark = baseline.serialize_and_benchmark(model, artifact_path, data["sample"])
    result.update({
        **spec, "status": "completed", "hyperparameters": model.get_params(),
        "complexity": baseline.complexity(model),
        "artifact": {"file_size_bytes": artifact_path.stat().st_size, "sha256": prep.digest(artifact_path), **parity},
        "measurements": {"training_seconds": training_seconds,
                         "validation_prediction_seconds": result.pop("validation_prediction_seconds"), **benchmark},
    })
    result["selection_metrics"] = selection_metrics(result)
    return result


def plan_signature(integrity, environment, references):
    return {
        "implementation": "phase-3b-v1",
        "development_sha256": {key: integrity[key]["sha256"] for key in baseline.DATASETS},
        "preprocessing_report_sha256": integrity["preprocessing_report_sha256"],
        "baselines_sha256": {key: r["artifact"]["sha256"] for key, r in references.items()},
        "packages": environment["versions"], "python": environment["python"],
        "workers": environment["forest_workers"], "native_threads": 1,
        "train_records": integrity["train"]["observations"], "validation_records": integrity["validation"]["observations"],
        "spaces": SPACES, "fixed": FIXED, "fit_cap_by_stage": {
            name: {str(stage): value for stage, value in caps.items()} for name, caps in STAGE_CAP.items()},
        "estimator_defaults_with_fixed_settings": {
            name: model.get_params() for name, model in baseline.estimators(environment["forest_workers"]).items()
            if name in SPACES
        },
        "fit_budget": {RF: 10, HGB: 14, "total": 24},
        "stage_one": stage_one(), "refinement": {key: [list(item) for item in values] for key, values in REFINEMENT.items()},
        "selection": {"primary": "nonnegative validation MAE; baseline eligible", "mae_tolerance_w_m2": TOLERANCE,
                      "secondary_max_worsening": GUARDS, "secondary_comparators": "MAE leader and same-family baseline",
                      "preferred_deployment_targets": PREFERRED,
                      "shortlist_order": ["meet all preferred targets", "artifact size", "single median",
                                          "RMSE", "MAE", "candidate identifier"],
                      "fallback": "MAE leader when no shortlisted candidate passes secondary guardrails"},
        "prediction_policy": "max(0, raw prediction); no upper bound or midnight override",
    }


def verify_checkpoint(plan, report, signature):
    if plan["signature"] != signature or report["signature"] != signature:
        raise ValueError("Checkpoint dataset or tuning configuration differs from this run")
    static = [spec for spec in plan["candidates"] if spec["stage"] == 1]
    if static != signature["stage_one"]:
        raise ValueError("Checkpoint Stage 1 configurations differ")
    by_id = {spec["id"]: spec for spec in plan["candidates"]}
    for key, result in report["trials"].items():
        spec = by_id.get(key)
        if spec is None or any(result.get(field) != value for field, value in spec.items()):
            raise ValueError(f"Trial checkpoint differs from planned configuration: {key}")
    if len(report["trials"]) > 24:
        raise ValueError("Checkpoint exceeds the fit budget")


def trial_row(result):
    row = {key: result.get(key) for key in ("id", "algorithm", "stage", "status", "error")}
    row["hyperparameters"] = json.dumps(result.get("hyperparameters", result.get("parameters")), sort_keys=True)
    if result["status"] != "completed":
        return row
    row.update(baseline.compare_row(result["id"], {**result, "kind": "baseline" if result["stage"] == 0 else "estimator"}))
    row["algorithm"] = result["algorithm"]
    row.update(result["selection_metrics"])
    row["validation_raw_min"] = result["validation"]["prediction_diagnostics"]["min"]
    row["validation_raw_negative_fraction"] = result["validation"]["clipping"]["affected_fraction"]
    row["validation_clipping_mbe_change"] = result["validation"]["clipping"]["mbe_change"]
    row["validation_nonnegative_zero_ghi_mae"] = result["validation"]["nonnegative"]["subsets"]["zero_irradiance"]["mae"]
    return row


def checkpoint(plan, report):
    report["budget_usage"] = {
        name: {"attempted": sum(r["algorithm"] == name for r in report["trials"].values()), "cap": sum(STAGE_CAP[name].values())}
        for name in SPACES
    }
    report["budget_usage"]["total"] = {"attempted": len(report["trials"]), "cap": 24}
    save_json(PLAN, plan)
    save_json(REPORT, report)
    for name in SPACES:
        entries = [report["baselines"][name]] + [r for r in report["trials"].values() if r["algorithm"] == name]
        save_csv(REPORTS / f"{name}_trials.csv", [trial_row(r) for r in entries])


def execute_stage(name, stage, plan, report, data, cache):
    for spec in plan["candidates"]:
        identifier = spec["id"]
        if spec["algorithm"] != name or spec["stage"] != stage or identifier in report["trials"]:
            continue
        report["trials"][identifier] = {**spec, "status": "running", "started_utc": utc_now()}
        checkpoint(plan, report)  # Reserve an attempt before entering fit.
        print(f"Fitting {identifier} {spec['parameters']}", flush=True)
        try:
            result = fit_candidate(spec, data, plan["signature"]["workers"], cache)
            print(f"  Clipped validation MAE {result['selection_metrics']['mae']:.4f} W/m2", flush=True)
        except (ValueError, OSError, RuntimeError, MemoryError, TypeError) as exc:
            result = {**spec, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            print(f"  FAILED {identifier}: {exc}", flush=True)
        report["trials"][identifier] = {**result, "finished_utc": utc_now()}
        checkpoint(plan, report)


def cache_directory(path):
    path = Path(path)
    temp = Path(tempfile.gettempdir()).resolve()
    if (path.parent.resolve() != temp or not path.name.startswith("nasa-power-3b-")
            or path.resolve() != path or not path.is_dir()):
        raise ValueError("The verified tuning cache is missing or outside the expected temporary directory")
    return path


def publish_model(chosen, cache, sample, integrity, environment):
    name = chosen["algorithm"]
    MODELS.mkdir(parents=True, exist_ok=True)
    path = MODELS / f"{name}_tuned.joblib"
    source = (prep.ROOT / chosen["artifact"]["path"] if chosen["stage"] == 0
              else cache / f"{chosen['id']}.joblib")
    model, _ = verified_load(source, chosen["artifact"])
    if (type(model).__name__ != type(estimator(
            {"algorithm": name, "parameters": varying(name, chosen["hyperparameters"])},
            environment["forest_workers"])).__name__
            or tuple(model.feature_names_in_) != prep.FEATURES or model.get_params() != chosen["hyperparameters"]):
        raise ValueError(f"Persisted estimator metadata differs: {chosen['id']}")
    before = model.predict(sample)
    with tempfile.TemporaryDirectory(prefix=".selected-", dir=MODELS) as directory:
        staged = Path(directory) / path.name
        shutil.copyfile(source, staged)
        loaded, _ = verified_load(staged, chosen["artifact"])
        after = loaded.predict(sample)
        delta = float(np.max(np.abs(before - after)))
        if delta > PARITY_ATOL:
            raise ValueError(f"Selected model prediction parity failed: {chosen['id']}")
        os.replace(staged, path)
    return {
        **prep.file_details(path, path), "candidate_id": chosen["id"], "class": type(model).__name__,
        "hyperparameters": model.get_params(), "training_sha256": integrity["train"]["sha256"],
        "training_observations": integrity["train"]["observations"],
        "validation_sha256": integrity["validation"]["sha256"], "features": prep.FEATURES,
        "feature_units": baseline.UNITS, "target": prep.TARGET, "target_definition": "Hourly mean global horizontal irradiance in W/m²",
        "compression": 0, "format": "Joblib", "versions": {"python": environment["python"], **environment["versions"]},
        "parity_sample_count": len(sample), "parity_absolute_tolerance_w_m2": PARITY_ATOL,
        "publication_parity_max_abs_delta": delta,
        "training_serialization_parity_max_abs_delta": chosen["artifact"].get("parity_max_abs_delta_w_m2"),
        "raw_prediction_diagnostics": chosen["validation"]["prediction_diagnostics"],
        "prediction_policy": "max(0, raw prediction)",
    }


def compare(selected, original):
    first = trial_row(original)
    last = trial_row(selected)
    keys = ("validation_raw_mae", "validation_nonnegative_mae", "validation_raw_rmse",
            "validation_nonnegative_rmse", "validation_nonnegative_r2", "validation_nonnegative_mbe",
            "daylight_mae", "positive_mae", "validation_nonnegative_zero_ghi_mae", "worst_location_mae",
            "location_std_mae", "mae_gap", "model_size_bytes", "training_seconds", "load_ms",
            "single_median_ms", "single_p95_ms", "batch_median_ms")
    result = {}
    for key in keys:
        old, new = first[key], last[key]
        delta = new - old
        result[key] = {"baseline": old, "selected": new, "absolute_change": delta,
                       "percentage_change": delta / old * 100 if old > 0 and key != "validation_nonnegative_mbe" else None}
    return result


def final_csvs(report, selected):
    rows = []
    for name in SPACES:
        rows.append({**trial_row(report["baselines"][name]), "comparison_role": "Phase 3A baseline"})
        changes = report["baseline_comparisons"][name]
        row = {**trial_row(selected[name]), "comparison_role": "Phase 3B selected"}
        for metric, delta in changes.items():
            row[f"{metric}_change"] = delta["absolute_change"]
            row[f"{metric}_change_pct"] = delta["percentage_change"]
        rows.append(row)
    save_csv(REPORTS / "tuned_comparison.csv", rows)
    for group, filename in (("location", "location_metrics.csv"), ("local_month", "monthly_metrics.csv"),
                            ("irradiance_range", "irradiance_range_metrics.csv")):
        rows = []
        for name in SPACES:
            for role, result in (("baseline", report["baselines"][name]), ("selected", selected[name])):
                for policy, groups in result["validation_groups"].items():
                    rows.extend({"algorithm": name, "candidate_id": result["id"], "role": role,
                                 "policy": policy, group: label, **metrics}
                                for label, metrics in groups[group].items())
        save_csv(REPORTS / filename, rows)


def write_documentation(report, selected):
    provisional = report["provisional_candidate"]
    gathered = []
    for name, result in selected.items():
        old = report["baselines"][name]["selection_metrics"]
        new = result["selection_metrics"]
        artifact = report["selected_artifacts"][name]
        gathered.append(
            f"### {name.replace('_', ' ').title()}\n\n"
            f"Selected `{result['id']}`. Clipped validation MAE changed from {old['mae']:.3f} to "
            f"{new['mae']:.3f} W/m² and RMSE changed from {old['rmse']:.3f} to {new['rmse']:.3f} W/m². "
            f"Artifact size changed from {old['size_mib']:.3f} to {new['size_mib']:.3f} MiB. "
            f"Median single inference was {new['single_median_ms']:.3f} ms.\n\n"
            f"- Artifact `{Path(artifact['path']).name}`\n"
            f"- SHA-256 `{artifact['sha256']}`\n"
            f"- Missed preferred targets {', '.join(preferred_misses(result)) or 'none'}\n\n"
            f"```json\n{json.dumps(result['hyperparameters'], indent=2)}\n```"
        )
    features = ", ".join(f"`{name}` ({unit})" for name, unit in baseline.UNITS.items())
    budget = report["budget_usage"]
    content = fr"""# NASA POWER Phase 3B model selection

The provisional candidate for Phase 3C is **{provisional['id']}**.
The search used validation MAE with the same nonnegative policy for every model.
Candidates within 0.5 W/m² of the MAE leader were compared on RMSE,
daylight and positive-GHI error, absolute bias, location consistency and
the training-validation gap before considering model size and latency.
The report records the shortlist, guardrail comparisons and any MAE-leader fallback.

## Training data and inputs

Models fit 210,432 NASA POWER Hourly observations from UTC 2020–2022.
Selection used 70,080 UTC 2023 observations at the same eight development sites.
London, Singapore and the UTC 2024 holdout remain reserved for Phase 3C.
The target `ghi_mean_w_m2` is hourly mean global horizontal irradiance in W/m².
Ordered features are {features}.

NASA Langley Research Center POWER supplies the data with CERES SYN1deg
solar and NASA GMAO MERRA-2 meteorological inputs. The data are listed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[POWER registry]({REGISTRY}) · [Project attribution](../../../data/nasa_power/ATTRIBUTION.md) ·
[Acquisition manifest](../../../data/nasa_power/metadata/acquisition_manifest.json)

## Search and selected artifacts

The search explored fixed first-stage configurations and refined recorded
centers with deterministic one-parameter changes. It attempted
{budget[RF]['attempted']} forest fits and {budget[HGB]['attempted']} boosting
fits against caps of 10 and 14. Existing baselines were verified and reused.
The artifacts use uncompressed Joblib and were checked on 1,000 development rows.
The common diagnostic prediction policy is `max(0, raw_prediction)`. Positive
predictions outside midpoint daylight are preserved.

{chr(10).join(gathered)}

## Reproduce

```powershell
.\.venv\Scripts\python.exe -B -u scripts/tune_nasa_power_models.py
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

[Search plan](../../../reports/nasa_power/phase_3b/search_plan.json) ·
[Full report](../../../reports/nasa_power/phase_3b/tuning_report.json) ·
[Baseline comparison](../../../reports/nasa_power/phase_3b/tuned_comparison.csv)

## Limitations

Repeated selection against the same 2023 validation data can inflate the
apparent improvement. The historical data describe grid-cell hourly means.
Live weather snapshots, elevation, weather models and solar-event conventions
can differ. Local reload times use the operating-system cache and do not
measure a Vercel cold start. Phase 3C must independently test and freeze the
candidate before considering deployment. Compression, hosted package limits
and runtime parity remain to be verified. No production model or new model
license is assigned here. NASA does not endorse these artifacts.
"""
    prep.acquisition.atomic_write(MODELS / "MODEL_SELECTION.md", content.encode("utf-8"))


def main():
    environment = baseline.environment()
    environment["native_libraries_before_limit"] = [
        {key: item[key] for key in ("user_api", "internal_api", "num_threads", "version")}
        for item in threadpool_info()
    ]
    data, integrity, attribution = development()
    if environment["versions"]["tzdata"] != integrity["tzdata"]:
        raise ValueError("The installed timezone database differs from preprocessing")
    if environment["disk_free_bytes"] < 2 * 1024**3 or shutil.disk_usage(tempfile.gettempdir()).free < 2 * 1024**3:
        raise RuntimeError("Insufficient disk space for verified candidate staging")
    available = environment["available_physical_memory_bytes"]
    if isinstance(available, int) and available < 1024**3:
        raise RuntimeError("Less than 1 GiB of physical memory is available for fitting")
    with threadpool_limits(limits=1):
        references = reconfirm_baselines(data, integrity)
        signature = plan_signature(integrity, environment, references)
        ref_params = {name: varying(name, ref["hyperparameters"]) for name, ref in references.items()}
        if PLAN.exists() and REPORT.exists():
            plan = json.loads(PLAN.read_text(encoding="utf-8"))
            report = json.loads(REPORT.read_text(encoding="utf-8"))
            verify_checkpoint(plan, report, signature)
            if plan["status"] == report["status"] == "complete":
                for entry in report["output_checksums"].values():
                    path = prep.ROOT / entry["path"]
                    if prep.file_details(path, path) != entry:
                        raise ValueError(f"Completed output has changed: {path.name}")
                print("Verified existing completed search. No fits repeated.", flush=True)
                return 0
            cache = cache_directory(plan["cache"])
            for key, result in report["trials"].items():
                if result["status"] == "running":
                    result.update(status="failed", error="Interrupted attempt counted toward fit budget; not repeated")
                if result["status"] == "completed":
                    path = cache / f"{key}.joblib"
                    if not path.is_file() or prep.digest(path) != result["artifact"]["sha256"]:
                        raise ValueError(f"Verified candidate cache is unavailable: {key}. No fit repeated.")
        elif PLAN.exists() or REPORT.exists():
            raise ValueError("An incomplete checkpoint pair exists. No fit started.")
        else:
            cache = Path(tempfile.mkdtemp(prefix="nasa-power-3b-")).resolve()
            plan = {"signature": signature, "status": "in_progress", "candidates": stage_one(), "cache": str(cache),
                    "baseline_ids": [ref["id"] for ref in references.values()]}
            report = {"signature": signature, "status": "in_progress", "started_utc": utc_now(), "environment": environment,
                      "dataset_verification": integrity, "source_attribution": attribution, "baselines": references,
                      "trials": {}, "features": prep.FEATURES, "feature_units": baseline.UNITS, "target": prep.TARGET,
                      "benchmark": {"single_repetitions": 100, "batch_repetitions": 10, "warmup": 1, "batch_size": 1000,
                                    "sample": "Evenly spaced validation rows, identical for all candidates",
                                    "load_cache": "Filesystem cache left in place; local comparison only"},
                      "test_results": "unrecorded", "file_integrity_verification": "unrecorded"}
        validate_specs(plan["candidates"], ref_params)
        checkpoint(plan, report)
        for name in SPACES:
            execute_stage(name, 1, plan, report, data, cache)
            results = [report["baselines"][name], *(r for r in report["trials"].values() if r["algorithm"] == name)]
            if not any(spec["algorithm"] == name and spec["stage"] == 2 for spec in plan["candidates"]):
                plan["candidates"].extend(stage_two(name, results, report["baselines"][name], plan["candidates"]))
                validate_specs(plan["candidates"], ref_params)
                checkpoint(plan, report)  # Record refinement configurations before fitting them.
            execute_stage(name, 2, plan, report, data, cache)

        selected = {}
        selection = {}
        all_eligible = []
        for name in SPACES:
            results = [report["baselines"][name], *(r for r in report["trials"].values() if r["algorithm"] == name)]
            selected[name], selection[name] = choose(results, report["baselines"])
            all_eligible.extend(r for r in results if r["status"] == "completed")
        best_mae = min(r["selection_metrics"]["mae"] for r in all_eligible)
        provisional, selection["overall"] = choose(list(selected.values()), report["baselines"], best_mae)
        report["selection"] = selection
        report["provisional_candidate"] = {"id": provisional["id"], "algorithm": provisional["algorithm"],
                                           "criteria": provisional["selection_metrics"], "production_validated": False}
        report["selected_artifacts"] = {
            name: publish_model(item, cache, data["sample"], integrity, environment) for name, item in selected.items()
        }
        report["baseline_comparisons"] = {name: compare(item, report["baselines"][name]) for name, item in selected.items()}
        report["limitations"] = [
            "Repeated validation selection is not an unbiased final estimate of generalization.",
            "The historical data are grid-cell hourly means; runtime weather has different sampling and sources.",
            "No reserved test metrics, compression results, Vercel bundle or hosted latency measurements.",
            "Phase 3A baseline fit times are historical. Phase 3B prediction and reload timings are local measurements.",
        ]
        report["finished_utc"] = utc_now()
        final_csvs(report, selected)
        write_documentation(report, selected)
        report["failed_configurations"] = [r["id"] for r in report["trials"].values() if r["status"] == "failed"]
        checkpoint(plan, report)
        plan["status"] = "complete"
        save_json(PLAN, plan)
        paths = sorted(REPORTS.glob("*.csv")) + [PLAN, MODELS / "MODEL_SELECTION.md"] + sorted(MODELS.glob("*.joblib"))
        report["output_checksums"] = {path.name: prep.file_details(path, path) for path in paths}
        report["status"] = "complete"
        save_json(REPORT, report)
        for spec in plan["candidates"]:
            (cache / f"{spec['id']}.joblib").unlink(missing_ok=True)
        cache.rmdir()
        print(f"Provisional candidate: {provisional['id']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
