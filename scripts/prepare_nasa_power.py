"""Verify and prepare the canonical NASA POWER Hourly exports offline."""

import csv
import hashlib
import io
import json
import math
import os
import platform
from collections import Counter
from datetime import datetime, timedelta, timezone
from functools import cache
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zoneinfo import ZoneInfo, reset_tzpath

from astral import Observer
from astral.sun import sunrise, sunset

if __package__:
    from . import download_nasa_power as acquisition
else:
    import download_nasa_power as acquisition


ROOT = acquisition.ROOT
DATA = acquisition.DATA
MANIFEST = acquisition.MANIFEST
REPORT = DATA / "metadata" / "preprocessing_report.json"
CONSOLIDATED = DATA / "processed" / "consolidated_dataset.csv"
PREPARED = DATA / "processed" / "prepared_dataset.csv"
PILOT = DATA / "raw" / "hyderabad_2023.csv"
FEATURES = (
    "Temperature", "Pressure", "Humidity", "Speed",
    "WindDirection_sin", "WindDirection_cos", "TimeOfDay_sin",
    "TimeOfDay_cos", "DaylightPosition",
)
TARGET = "ghi_mean_w_m2"
KEY = ("location_id", "interval_start_utc")
PREPARED_COLUMNS = (*KEY, *FEATURES, TARGET)
CONSOLIDATED_COLUMNS = (
    *KEY, "latitude", "longitude", "iana_timezone", "source_year", "source_file",
    "manifest_file", "source_sha256", *acquisition.TIME_COLUMNS, *acquisition.PARAMETERS,
    *FEATURES[:4], "wind_direction_degrees", "interval_end_utc", "interval_midpoint_utc",
    "interval_midpoint_local", "local_date", "local_clock_time", "utc_offset_seconds",
    "dst_fold", "sunrise_local", "sunset_local", "sunrise_clock", "sunset_clock",
    "solar_event_status", "sunrise_overlap", "sunset_overlap", "data_quality_status", TARGET,
)
EXPECTED_ROWS = 438_480
HOUR = timedelta(hours=1)
HALF_HOUR = HOUR / 2
ELEVATION = 0
CORE_DIAGNOSTICS = (
    "sunrise_overlap", "sunset_overlap", "calm_wind",
    "positive_ghi_outside_midpoint_daylight", "unusual_values",
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_details(path, published_path):
    return {
        "path": published_path.relative_to(ROOT).as_posix(),
        "file_size_bytes": path.stat().st_size,
        "sha256": digest(path),
    }


def utc_string(timestamp):
    return timestamp.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def canonical_sources(manifest):
    expected = {
        (DATA / "raw" / city / f"{year}.csv").relative_to(ROOT).as_posix(): (city, year)
        for city, year in acquisition.TARGETS
    }
    records = manifest["downloads"]
    if records.keys() != expected.keys():
        raise ValueError(f"Unexpected manifest membership. Missing {sorted(expected.keys() - records.keys())}; "
                         f"extra {sorted(records.keys() - expected.keys())}")
    for key, (city, year) in sorted(expected.items()):
        record = records[key]
        latitude, longitude, zone = acquisition.LOCATIONS[city]
        required = {
            "relative_file_path": key, "location": city, "latitude": float(latitude),
            "longitude": float(longitude), "iana_timezone": zone, "time_standard": "UTC",
            "start_date": f"{year}-01-01", "end_date": f"{year}-12-31",
            "observations": acquisition.expected_hours(year), "community": "RE",
            "parameters": list(acquisition.PARAMETERS), "http_status": 200,
        }
        differences = [field for field, value in required.items() if record.get(field) != value]
        if differences:
            raise ValueError(f"{key}: invalid manifest fields {differences}")
        path = ROOT / key
        if path.resolve() != path:
            raise ValueError(f"Canonical path resolves elsewhere: {key}")
        yield city, year, path, record


def verify_sources(manifest):
    sources = list(canonical_sources(manifest))
    raw_paths = {path for path in (DATA / "raw").rglob("*.csv") if path != PILOT}
    expected = {path for _, _, path, _ in sources}
    if raw_paths != expected:
        raise ValueError(f"Raw directory differs from manifest. Missing {sorted(expected - raw_paths)}; "
                         f"extra {sorted(raw_paths - expected)}")
    totals = {name: Counter(dict.fromkeys(acquisition.PARAMETERS, 0))
              for name in ("blank_values", "missing_indicators", "non_numeric_values")}
    structural = Counter(dict.fromkeys((
        "duplicate_timestamps", "out_of_order_timestamps", "invalid_timestamps",
        "wrong_year_timestamps", "missing_hourly_intervals", "bad_width_rows",
    ), 0))
    for city, year, path, record in sources:
        try:
            acquisition.verify_file(path, record, city, year)
        except (ValueError, OSError, csv.Error) as exc:
            raise ValueError(f"{path.name} ({city}): {exc}") from exc
        for name, counts in totals.items():
            counts.update(record["data_quality"][name])
        for name in structural:
            structural[name] += record["data_quality"][name]
    return sources, totals, structural


def intervals(row, zone):
    start = datetime(*(int(row[name]) for name in acquisition.TIME_COLUMNS), tzinfo=timezone.utc)
    midpoint = start + HALF_HOUR
    return start, start + HOUR, midpoint, midpoint.astimezone(zone)


@cache
def solar_events(city, latitude, longitude, zone, local_date):
    """Return ordinary same-date events or reject unsupported astronomical days."""
    observer = Observer(latitude, longitude, ELEVATION)
    try:
        rise = sunrise(observer, date=local_date, tzinfo=zone)
        set_time = sunset(observer, date=local_date, tzinfo=zone)
    except ValueError as exc:
        raise ValueError(f"Solar events unavailable for {city} on {local_date}: {exc}") from exc
    if (rise.date() != local_date or set_time.date() != local_date
            or rise.astimezone(timezone.utc) >= set_time.astimezone(timezone.utc)
            or clock_minutes(rise) >= clock_minutes(set_time)):
        raise ValueError(f"Invalid solar event ordering for {city} on {local_date}")
    return rise, set_time


def clock_minutes(timestamp):
    # Use the same minute truncation as the browser and weather adapter.
    return timestamp.hour * 60 + timestamp.minute


def event_overlap(start, end, event):
    return start <= event.astimezone(timezone.utc) < end


def metric_values(row):
    values = {}
    for name in acquisition.PARAMETERS:
        try:
            value = float(row[name])
        except (ValueError, TypeError):
            raise ValueError(f"{name}: missing or nonnumeric value") from None
        if value == -999 or not math.isfinite(value):
            raise ValueError(f"{name}: NASA missing indicator or nonfinite value")
        values[name] = value
    if (values["ALLSKY_SFC_SW_DWN"] < 0 or values["T2M"] <= -273.15
            or not 0 < values["PS"] <= 120 or not 0 <= values["RH2M"] <= 100
            or values["WS10M"] < 0 or not 0 <= values["WD10M"] <= 360):
        raise ValueError(f"Measurement outside a physical or supported range: {values}")
    return values


def hourly_mean(irradiation, duration):
    return irradiation / (duration.total_seconds() / 3600)


def features(values, midpoint, rise, set_time):
    current, morning, evening = map(clock_minutes, (midpoint, rise, set_time))
    if morning >= evening:
        raise ValueError("Sunset must be later than sunrise at minute resolution")
    direction = math.radians(values["WD10M"] % 360)
    time_angle = 2 * math.pi * current / 1440
    daylight = (current - morning) / (evening - morning) if morning <= current <= evening else -1.0
    return (
        values["T2M"], values["PS"], values["RH2M"], values["WS10M"],
        math.sin(direction), math.cos(direction), math.sin(time_angle), math.cos(time_angle),
        daylight,
    )


def validate_prepared(numeric):
    temperature, pressure, humidity, speed, *derived, target = numeric
    daylight = derived[-1]
    if (not all(map(math.isfinite, numeric)) or temperature <= -273.15
            or not 0 < pressure <= 120 or not 0 <= humidity <= 100 or speed < 0 or target < 0
            or any(abs(value) > 1 + 1e-12 for value in derived[:-1])
            or not (daylight == -1 or 0 <= daylight <= 1)):
        raise ValueError(f"Invalid prepared numeric values: {numeric}")


def rows_from_source(path, record):
    payload = path.read_bytes()
    if len(payload) != record["file_size_bytes"] or acquisition.sha256(payload) != record["sha256"]:
        raise ValueError(f"Raw file changed after verification: {path}")
    content = payload.decode("utf-8-sig")
    return csv.DictReader(io.StringIO(content[len(record["original_metadata_header"]):]))


def write_datasets(sources, consolidated_path, prepared_path, report):
    diagnostics = Counter(dict.fromkeys(CORE_DIAGNOSTICS, 0))
    report["diagnostics"] = diagnostics
    previous = None
    with (consolidated_path.open("w", encoding="utf-8", newline="") as consolidated,
          prepared_path.open("w", encoding="utf-8", newline="") as prepared):
        detailed = csv.writer(consolidated, lineterminator="\n")
        model = csv.writer(prepared, lineterminator="\n")
        detailed.writerow(CONSOLIDATED_COLUMNS)
        model.writerow(PREPARED_COLUMNS)
        for city, year, path, record in sources:
            latitude, longitude = record["latitude"], record["longitude"]
            zone = ZoneInfo(record["iana_timezone"])
            source_file = record["relative_file_path"]
            for row in rows_from_source(path, record):
                start, end, midpoint, local = intervals(row, zone)
                stamp = utc_string(start)
                key = (city, stamp)
                if previous is not None and key <= previous:
                    raise ValueError(f"Duplicate or out-of-order record: {key}")
                previous = key
                try:
                    values = metric_values(row)
                    rise, set_time = solar_events(city, latitude, longitude, zone, local.date())
                    vector = features(values, local, rise, set_time)
                    target = hourly_mean(values["ALLSKY_SFC_SW_DWN"], end - start)
                    validate_prepared((*vector, target))
                except ValueError as exc:
                    if str(exc).startswith(("Solar events unavailable", "Invalid solar event")):
                        report["solar_event_failures"] += 1
                    report["rejected_observations"] += 1
                    report["rejection_reasons"].append({"source_file": source_file, "utc_start": stamp, "reason": str(exc)})
                    raise ValueError(f"{source_file} at {stamp}: {exc}") from exc
                rise_overlap = event_overlap(start, end, rise)
                set_overlap = event_overlap(start, end, set_time)
                # Quality bounds flag unusual values without changing otherwise valid inputs.
                unusual = any(not lo <= values[name] <= hi
                              for name, (_, lo, hi) in acquisition.PARAMETERS.items())
                diagnostics["sunrise_overlap"] += rise_overlap
                diagnostics["sunset_overlap"] += set_overlap
                diagnostics["calm_wind"] += values["WS10M"] == 0
                diagnostics["positive_ghi_outside_midpoint_daylight"] += target > 0 and vector[-1] == -1
                diagnostics["unusual_values"] += unusual
                detailed.writerow((
                    *key, latitude, longitude, zone.key, year, source_file,
                    MANIFEST.relative_to(ROOT).as_posix(), record["sha256"],
                    *(row[name] for name in (*acquisition.TIME_COLUMNS, *acquisition.PARAMETERS)),
                    *vector[:4], values["WD10M"], utc_string(end), utc_string(midpoint),
                    local.isoformat(), local.date().isoformat(), local.strftime("%H:%M"),
                    int(local.utcoffset().total_seconds()), local.fold, rise.isoformat(),
                    set_time.isoformat(), rise.strftime("%H:%M"), set_time.strftime("%H:%M"),
                    "ok", int(rise_overlap), int(set_overlap), "unusual" if unusual else "ok", target,
                ))
                model.writerow((*key, *vector, target))
                report["consolidated_observations"] += 1
                report["prepared_observations"] += 1
            print(f"Prepared {city} {year}", flush=True)


def main():
    started = perf_counter()
    # Reproducibly use the approved wheel even where a system IANA database exists.
    if version("astral") != "3.2" or version("tzdata") != "2026.5":
        raise ValueError("Use the pinned Astral 3.2 and tzdata 2026.5 environment")
    reset_tzpath(())
    ZoneInfo.clear_cache()
    solar_events.cache_clear()
    report = {
        "implementation_version": "1.0", "status": "incomplete",
        "execution_timestamp_utc": utc_string(datetime.now(timezone.utc)),
        "versions": {"python": platform.python_version(),
                     **{name: version(name) for name in ("pandas", "numpy", "astral", "tzdata")}},
        "verified_raw_files": 0, "raw_observations": 0, "consolidated_observations": 0,
        "prepared_observations": 0, "rejected_observations": 0, "rejection_reasons": [],
        "solar_event_failures": 0,
        "units": {"Temperature": "°C", "Pressure": "surface kPa", "Humidity": "%",
                  "Speed": "m/s", "wind_direction_degrees": "degrees clockwise from north (from)",
                  "ALLSKY_SFC_SW_DWN": "Wh/m²", TARGET: "W/m²"},
        "target_definition": "Hourly mean global horizontal irradiance, source Wh/m² divided by elapsed hours",
        "intervals": "UTC start key, UTC end +1 hour, midpoint +30 minutes, IANA civil midpoint for features",
        "observer_elevation_metres": ELEVATION,
        "solar_events": "Astral apparent solar limb crossing with refraction; full times retained; HH:MM truncated for features",
        "feature_order": FEATURES,
        "feature_calculations": "Metric passthrough; sin/cos of wind radians and midpoint minutes times 2π/1440; inclusive daylight fraction or -1",
        "peak_memory_bytes": "unrecorded",
        "source_attribution": {
            "local": "data/nasa_power/ATTRIBUTION.md", "project": "https://power.larc.nasa.gov/",
            "license": acquisition.LICENSE, "upstream": ["CERES SYN1deg", "NASA GMAO MERRA-2"],
        },
        "tests": "unrecorded until the test suite is run",
        "limitations": [
            "Requested city coordinates identify gridded weather rather than point observations.",
            "Astral uses a nominal unobstructed horizon at zero observer elevation.",
            "Live Open-Meteo event parity and exact NSRDB temporal alignment are unresolved.",
            "Exact service, data release and upstream versions are unrecorded where absent from the manifest.",
        ],
    }
    try:
        manifest_bytes = MANIFEST.read_bytes()
        report["input_manifest_sha256"] = acquisition.sha256(manifest_bytes)
        sources, missing, structural = verify_sources(json.loads(manifest_bytes))
        report["verified_raw_files"] = len(sources)
        report["raw_observations"] = sum(record["observations"] for _, _, _, record in sources)
        report["missing_and_invalid_values"] = missing
        report["timestamp_checks"] = structural
        if report["raw_observations"] != EXPECTED_ROWS:
            raise ValueError(f"Unexpected canonical row count: {report['raw_observations']}")
        if any(sum(counts.values()) for counts in missing.values()):
            raise ValueError("Invalid raw measurements detected. See missing_and_invalid_values.")
        CONSOLIDATED.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".prepare-", dir=CONSOLIDATED.parent) as temporary:
            temp = Path(temporary)
            outputs = {path: temp / path.name for path in (CONSOLIDATED, PREPARED)}
            write_datasets(sources, outputs[CONSOLIDATED], outputs[PREPARED], report)
            if not report["raw_observations"] == report["consolidated_observations"] == report["prepared_observations"]:
                raise ValueError("Raw, consolidated, and prepared observation counts differ")
            report["outputs"] = {path.name: file_details(staged, path) for path, staged in outputs.items()}
            for path, staged in outputs.items():
                os.replace(staged, path)
        report["status"] = "prepared"
    except (OSError, ValueError, csv.Error) as exc:
        report["failure"] = str(exc)
        raise
    finally:
        report["unique_location_date_calculations"] = solar_events.cache_info().misses
        report["preparation_seconds"] = round(perf_counter() - started, 3)
        acquisition.save_json(REPORT, report)


if __name__ == "__main__":
    main()
