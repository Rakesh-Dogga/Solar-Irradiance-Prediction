"""Assign prepared NASA POWER rows to the approved UTC and location partitions."""

import csv
import json
import os
from collections import Counter
from datetime import datetime, timezone
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

if __package__:
    from . import prepare_nasa_power as prep
else:
    import prepare_nasa_power as prep


SPLITS = prep.DATA / "splits"
HOLDOUTS = frozenset(("london", "singapore"))
DEVELOPMENT = frozenset(prep.acquisition.LOCATIONS) - HOLDOUTS
EXPECTED_COUNTS = {"train": 210_432, "validation": 70_080,
                   "temporal_test": 70_272, "geographical_test": 87_696}


def partition_for(city, year):
    if city not in prep.acquisition.LOCATIONS or year not in prep.acquisition.YEARS:
        raise ValueError(f"Unapproved location or UTC year: {city}, {year}")
    if city in HOLDOUTS:
        return "geographical_test"
    if year <= 2022:
        return "train"
    return "validation" if year == 2023 else "temporal_test"


def check_key(row, previous):
    city, stamp = row[:2]
    instant = datetime.fromisoformat(stamp)
    if (instant.tzinfo != timezone.utc or stamp != prep.utc_string(instant)
            or instant.minute or instant.second or instant.microsecond):
        raise ValueError(f"Expected a canonical UTC hourly start: {stamp}")
    key = (city, stamp)
    if previous is not None and key <= previous:
        raise ValueError(f"Duplicate or out-of-order record: {key}")
    return key, instant.year


def assign_rows(prepared, consolidated, writers):
    if tuple(next(prepared, [])) != prep.PREPARED_COLUMNS:
        raise ValueError("Prepared columns do not match the approved feature allowlist")
    if tuple(next(consolidated, [])) != prep.CONSOLIDATED_COLUMNS:
        raise ValueError("Unexpected consolidated schema")
    aligned_fields = (*prep.KEY, *prep.FEATURES[:4], prep.TARGET)
    pairs = [(prep.PREPARED_COLUMNS.index(field), prep.CONSOLIDATED_COLUMNS.index(field))
             for field in aligned_fields]
    source_index = prep.CONSOLIDATED_COLUMNS.index("source_file")
    counts = Counter()
    city_year_counts = Counter()
    previous = None
    for row, detailed in zip_longest(prepared, consolidated):
        if row is None or detailed is None:
            raise ValueError("Prepared and consolidated row counts differ")
        if len(row) != len(prep.PREPARED_COLUMNS) or len(detailed) != len(prep.CONSOLIDATED_COLUMNS):
            raise ValueError("Unexpected field count")
        if any(row[left] != detailed[right] for left, right in pairs):
            raise ValueError(f"Prepared and consolidated rows disagree at {row[:2]}")
        key, year = check_key(row, previous)
        city, _ = key
        if detailed[source_index] != f"data/nasa_power/raw/{city}/{year}.csv":
            raise ValueError(f"Unapproved source for {key}: {detailed[source_index]}")
        previous = key
        prep.validate_prepared(tuple(map(float, row[2:])))
        name = partition_for(city, year)
        writers[name].writerow(row)
        city_year_counts[city, year] += 1
        counts[name] += 1
    return counts, city_year_counts


def verify_counts(counts, city_year_counts):
    expected = {(city, year): prep.acquisition.expected_hours(year)
                for city, year in prep.acquisition.TARGETS}
    if city_year_counts != expected:
        differences = {f"{city}/{year}": {"expected": hours,
                                         "actual": city_year_counts[city, year]}
                       for (city, year), hours in expected.items()
                       if hours != city_year_counts[city, year]}
        raise ValueError(f"Location-year count differences: {differences}")
    if counts != EXPECTED_COUNTS or sum(counts.values()) != prep.EXPECTED_ROWS:
        raise ValueError(f"Expected partition counts {EXPECTED_COUNTS}, found {dict(counts)}")


def main():
    from contextlib import ExitStack

    started = perf_counter()
    report = json.loads(prep.REPORT.read_text(encoding="utf-8"))
    if report["status"] not in ("prepared", "complete"):
        raise ValueError("Preparation must finish successfully before splitting")
    if prep.digest(prep.MANIFEST) != report["input_manifest_sha256"]:
        raise ValueError("The acquisition manifest changed after preparation")
    for path in (prep.PREPARED, prep.CONSOLIDATED):
        if prep.file_details(path, path) != report["outputs"][path.name]:
            raise ValueError(f"Prepared inputs do not match the preprocessing report: {path}")
    SPLITS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".split-", dir=SPLITS) as temporary:
        temp = Path(temporary)
        paths = {name: temp / f"{name}.csv" for name in EXPECTED_COUNTS}
        with ExitStack() as stack:
            writers = {}
            for name, path in paths.items():
                handle = stack.enter_context(path.open("w", encoding="utf-8", newline=""))
                writers[name] = csv.writer(handle, lineterminator="\n")
                writers[name].writerow(prep.PREPARED_COLUMNS)
            prepared = stack.enter_context(prep.PREPARED.open(encoding="utf-8", newline=""))
            consolidated = stack.enter_context(prep.CONSOLIDATED.open(encoding="utf-8", newline=""))
            counts, city_year_counts = assign_rows(csv.reader(prepared), csv.reader(consolidated), writers)
            verify_counts(counts, city_year_counts)
        for name, path in paths.items():
            final_path = SPLITS / path.name
            report["outputs"][path.name] = prep.file_details(path, final_path)
            os.replace(path, final_path)
            print(f"{name}: {counts[name]:,} rows", flush=True)
    report["status"] = "complete"
    report["partitions"] = {
        name: {
            "observations": counts[name],
            "location_year_counts": {f"{city}/{year}": count
                                     for (city, year), count in city_year_counts.items()
                                     if partition_for(city, year) == name},
        }
        for name in EXPECTED_COUNTS
    }
    report["leakage_checks"] = {
        "approved_location_and_utc_year_membership": True, "pairwise_disjoint": True,
        "every_prepared_record_assigned_once": True, "strictly_sorted_unique_keys": True,
        "canonical_provenance_only": True, "target_and_ids_excluded_from_feature_allowlist": True,
        "learned_preprocessing": "none", "future_observations_used": False,
        "final_tests_used_for_selection": False,
    }
    report["output_storage_bytes"] = sum(item["file_size_bytes"] for item in report["outputs"].values())
    report["splitting_seconds"] = round(perf_counter() - started, 3)
    prep.acquisition.save_json(prep.REPORT, report)


if __name__ == "__main__":
    main()
