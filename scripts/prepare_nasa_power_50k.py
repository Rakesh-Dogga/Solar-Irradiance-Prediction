"""Build the 2024 portfolio dataset from existing NASA POWER exports."""

import csv
import io
import json
import random
from collections import Counter, defaultdict
from zoneinfo import ZoneInfo, reset_tzpath

from . import prepare_nasa_power as prep


YEAR = 2024
SEED = 42
ROWS_PER_LOCATION = 5_000
DATASET = prep.DATA / "prepared" / "solar_irradiance_2024_50k.csv"
LOCATIONS = tuple(sorted(prep.acquisition.LOCATIONS))


def valid_records(city, path, metadata):
    """Reuse the project's measurement, time, and model-value validation."""
    zone = ZoneInfo(metadata["iana_timezone"])
    groups = defaultdict(list)
    seen = set()
    rejected = Counter()
    for row in prep.rows_from_source(path, metadata):
        try:
            if None in row:
                raise ValueError("Unexpected extra columns")
            start, end, _, local = prep.intervals(row, zone)
            if start.year != YEAR:
                raise ValueError("Timestamp is outside the dataset year")
            if start in seen:
                rejected["duplicate"] += 1
                continue
            values = prep.metric_values(row)
            rise, setting = prep.solar_events(city, metadata["latitude"], metadata["longitude"], zone, local.date())
            vector = prep.features(values, local, rise, setting)
            target = prep.hourly_mean(values["ALLSKY_SFC_SW_DWN"], end - start)
            prep.validate_prepared((*vector, target))
        except (TypeError, ValueError):
            rejected["invalid or missing"] += 1
            continue
        seen.add(start)
        groups[start.month, start.hour, vector[-1] >= 0].append((city, prep.utc_string(start), *vector, target))
    return groups, rejected


def sample_records(groups, rng):
    available = sum(map(len, groups.values()))
    wanted = min(ROWS_PER_LOCATION, available)
    selected = []
    running_total = 0
    for key in sorted(groups):
        group = groups[key]
        running_total += len(group)
        # Round cumulative quotas so small rounding differences never change the total.
        quota = running_total * wanted // available - len(selected)
        selected.extend(rng.sample(group, quota))
    return sorted(selected, key=lambda row: row[1])


def main():
    reset_tzpath(())  # Use the installed tzdata package, as in canonical preprocessing.
    ZoneInfo.clear_cache()
    manifest = json.loads(prep.MANIFEST.read_text(encoding="utf-8"))
    rng = random.Random(SEED)
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(prep.PREPARED_COLUMNS)
    total = 0
    for city, year, path, metadata in prep.canonical_sources(manifest):
        if year != YEAR:
            continue
        groups, rejected = valid_records(city, path, metadata)
        selected = sample_records(groups, rng)
        writer.writerows(selected)
        total += len(selected)
        print(f"{city}: {len(selected):,} selected from {sum(map(len, groups.values())):,} valid; "
              f"{rejected['invalid or missing']} invalid/missing, {rejected['duplicate']} duplicates", flush=True)
        if len(selected) < ROWS_PER_LOCATION:
            print(f"{city}: shortfall of {ROWS_PER_LOCATION - len(selected):,} unique valid records", flush=True)
    prep.acquisition.atomic_write(DATASET, output.getvalue().encode("utf-8"))
    print(f"Saved {total:,} records to {DATASET.relative_to(prep.ROOT)}", flush=True)


if __name__ == "__main__":
    main()
