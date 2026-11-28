"""Acquire and verify the NASA POWER Hourly city-year CSV exports."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import tempfile
import time
from collections import Counter
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "nasa_power"
MANIFEST = DATA / "metadata" / "acquisition_manifest.json"
REPORT = DATA / "metadata" / "acquisition_report.json"
API = "https://power.larc.nasa.gov/api/temporal/hourly/point"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
YEARS = range(2020, 2025)
LOCATIONS = {
    "hyderabad": ("17.3850", "78.4867", "Asia/Kolkata"),
    "mumbai": ("19.0760", "72.8777", "Asia/Kolkata"),
    "jaisalmer": ("26.9157", "70.9083", "Asia/Kolkata"),
    "singapore": ("1.3521", "103.8198", "Asia/Singapore"),
    "dubai": ("25.2048", "55.2708", "Asia/Dubai"),
    "london": ("51.5074", "-0.1278", "Europe/London"),
    "phoenix": ("33.4484", "-112.0740", "America/Phoenix"),
    "honolulu": ("21.3099", "-157.8581", "Pacific/Honolulu"),
    "sydney": ("-33.8688", "151.2093", "Australia/Sydney"),
    "cape_town": ("-33.9249", "18.4241", "Africa/Johannesburg"),
}
PARAMETERS = {
    "ALLSKY_SFC_SW_DWN": ("Wh/m^2", 0, 1500),
    "T2M": ("C", -100, 65),
    "PS": ("kPa", 30, 110),
    "RH2M": ("%", 0, 100),
    "WS10M": ("m/s", 0, 120),
    "WD10M": ("Degrees", 0, 360),
}
INITIAL = ("hyderabad", 2023)
TARGETS = (INITIAL,) + tuple(
    (city, year) for city in LOCATIONS for year in YEARS if (city, year) != INITIAL
)
TIME_COLUMNS = ("YEAR", "MO", "DY", "HR")
UNRECORDED = "unrecorded"
ATTEMPTS = 4
REQUEST_DELAY = 3
MAX_RETRY_WAIT = 120
MAX_RESPONSE_BYTES = 5 * 1024 * 1024


class ValidationError(ValueError):
    def __init__(self, message, quality=None):
        super().__init__(message)
        self.quality = quality


class RetryWindowError(ValidationError):
    """Stop the batch when the server asks us to wait beyond the retry budget."""


def now():
    return datetime.now(timezone.utc)


def request_url(city, year):
    latitude, longitude, _ = LOCATIONS[city]
    return requests.Request("GET", API, params={
        "community": "RE",
        "time-standard": "UTC",
        "start": f"{year}0101",
        "end": f"{year}1231",
        "latitude": latitude,
        "longitude": longitude,
        "parameters": ",".join(PARAMETERS),
        "format": "CSV",
    }).prepare().url


def expected_hours(year):
    return (date(year + 1, 1, 1) - date(year, 1, 1)).days * 24


def validate_csv(payload, city, year):
    content = payload.decode("utf-8-sig")
    lines = content.splitlines(keepends=True)
    if not lines or lines[0].strip() != "-BEGIN HEADER-":
        raise ValidationError("Missing NASA POWER CSV header")
    try:
        end = next(i for i, line in enumerate(lines) if line.strip() == "-END HEADER-")
    except StopIteration:
        raise ValidationError("Missing end of NASA POWER CSV header") from None
    header = "".join(lines[:end + 1])
    if not re.search(r"NASA[/ ]POWER[^\r\n]*Hourly", header, re.IGNORECASE):
        raise ValidationError("Header does not identify NASA POWER Hourly data")
    if not re.search(
        rf"Dates[^\r\n]*01/01/{year}\s+through\s+12/31/{year}\s+in\s+UTC\b",
        header, re.IGNORECASE,
    ):
        raise ValidationError("Header does not confirm the requested full year in UTC")
    coordinates = re.search(
        r"Location:\s*Latitude\s+([-+\d.]+)\s+Longitude\s+([-+\d.]+)",
        header, re.IGNORECASE,
    )
    if not coordinates or any(
        abs(float(actual) - float(expected)) > 0.00005
        for actual, expected in zip(coordinates.groups(), LOCATIONS[city][:2])
    ):
        raise ValidationError("Header location does not match the requested coordinates")

    sources = {}
    units = {}
    for parameter, (unit, _, _) in PARAMETERS.items():
        match = re.search(rf"^{parameter}[ \t]+(.+?)\s+\(([^()]+)\)\s*$", header, re.MULTILINE)
        if not match:
            raise ValidationError(f"Missing parameter description or units for {parameter}")
        sources[parameter], units[parameter] = match.groups()
        actual_unit = units[parameter].casefold().replace("²", "^2").replace(" ", "")
        if actual_unit != unit.casefold():
            raise ValidationError(f"Unexpected units for {parameter}: {units[parameter]!r}")

    reader = csv.reader(lines[end + 1:], strict=True)
    columns = next(reader, [])
    if tuple(columns[:4]) != TIME_COLUMNS or sorted(columns[4:]) != sorted(PARAMETERS):
        raise ValidationError(f"Unexpected CSV columns: {columns}")

    missing_marker = re.search(r"outside of the sources availability range:\s*(-?[\d.]+)", header)
    missing_values = {-999.0}
    if missing_marker:
        missing_values.add(float(missing_marker[1]))

    quality = {
        "columns": columns,
        "observations": 0,
        "expected_observations": expected_hours(year),
        "duplicate_timestamps": 0,
        "out_of_order_timestamps": 0,
        "invalid_timestamps": 0,
        "wrong_year_timestamps": 0,
        "missing_hourly_intervals": 0,
        "bad_width_rows": 0,
        "blank_values": dict.fromkeys(PARAMETERS, 0),
        "missing_indicators": dict.fromkeys(PARAMETERS, 0),
        "non_numeric_values": dict.fromkeys(PARAMETERS, 0),
        "physically_questionable_values": dict.fromkeys(PARAMETERS, 0),
    }
    seen = set()
    previous = None
    for row in reader:
        if not row:
            continue
        quality["observations"] += 1
        if len(row) != len(columns):
            quality["bad_width_rows"] += 1
            continue
        try:
            hour = datetime(*(int(value) for value in row[:4]))
        except ValueError:
            quality["invalid_timestamps"] += 1
            continue
        if hour.year != year:
            quality["wrong_year_timestamps"] += 1
        else:
            if hour in seen:
                quality["duplicate_timestamps"] += 1
            seen.add(hour)
        if previous is not None and hour < previous:
            quality["out_of_order_timestamps"] += 1
        previous = hour
        for parameter, raw in zip(columns[4:], row[4:]):
            if not raw.strip():
                quality["blank_values"][parameter] += 1
                continue
            try:
                value = float(raw)
                if not math.isfinite(value):
                    raise ValueError
            except ValueError:
                quality["non_numeric_values"][parameter] += 1
                continue
            _, lower, upper = PARAMETERS[parameter]
            if value in missing_values:
                quality["missing_indicators"][parameter] += 1
            elif not lower <= value <= upper:
                quality["physically_questionable_values"][parameter] += 1

    quality["missing_hourly_intervals"] = expected_hours(year) - len(seen)
    quality["first_timestamp_utc"] = min(seen).isoformat() + "Z" if seen else None
    quality["last_timestamp_utc"] = max(seen).isoformat() + "Z" if seen else None
    structural = {
        key: quality[key] for key in (
            "duplicate_timestamps", "out_of_order_timestamps", "invalid_timestamps",
            "wrong_year_timestamps", "missing_hourly_intervals", "bad_width_rows",
        ) if quality[key]
    }
    if structural:
        raise ValidationError(f"Invalid hourly structure: {structural}", quality)
    return header, sources, units, quality


def atomic_write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_json(path, content):
    atomic_write(path, (json.dumps(content, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def retry_after(value):
    if not value:
        return 0
    try:
        return max(0, int(value))
    except ValueError:
        try:
            return max(0, (parsedate_to_datetime(value) - now()).total_seconds())
        except (ValueError, TypeError, OverflowError):
            return 0


def fetch(session, url):
    for attempt in range(1, ATTEMPTS + 1):
        wait = REQUEST_DELAY * 2 ** (attempt - 1)
        server_wait = 0
        rate_limited = False
        try:
            with session.get(url, timeout=(15, 90), stream=True, allow_redirects=False) as response:
                status = response.status_code
                if status == 200:
                    if any(kind in response.headers.get("Content-Type", "").lower()
                           for kind in ("html", "json", "xml")):
                        raise ValidationError("API returned a non-CSV content type")
                    body = bytearray()
                    for chunk in response.iter_content(64 * 1024):
                        body.extend(chunk)
                        if len(body) > MAX_RESPONSE_BYTES:
                            raise ValidationError("Response exceeds the annual CSV size limit")
                    return bytes(body), dict(response.headers), status
                if status not in (408, 429) and not 500 <= status <= 599:
                    raise ValidationError(f"HTTP {status}")
                problem = f"HTTP {status}"
                server_wait = retry_after(response.headers.get("Retry-After"))
                rate_limited = status == 429
                wait = max(wait, server_wait)
        except requests.exceptions.SSLError:
            raise
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError,
                requests.exceptions.ChunkedEncodingError) as error:
            problem = str(error)
        if wait > MAX_RETRY_WAIT or (attempt == ATTEMPTS and (server_wait or rate_limited)):
            raise RetryWindowError(
                f"Acquisition paused after attempt {attempt}: {problem}. "
                f"Wait at least {math.ceil(wait)}s before resuming."
            )
        if attempt == ATTEMPTS:
            raise ValidationError(f"Request failed after {attempt} attempts: {problem}")
        print(f"  Attempt {attempt} failed ({problem}). Retrying in {wait:.0f}s.", flush=True)
        time.sleep(wait)


def record_version(header, headers, names, pattern):
    lower_headers = {key.lower(): value for key, value in headers.items()}
    for name in names:
        if lower_headers.get(name):
            return lower_headers[name]
    match = re.search(pattern, header, re.IGNORECASE | re.MULTILINE)
    return match[1].strip() if match else UNRECORDED


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def verify_file(path, record, city, year):
    payload = path.read_bytes()
    if len(payload) != record["file_size_bytes"] or sha256(payload) != record["sha256"]:
        raise ValidationError("Existing CSV does not match the manifest; file left intact")
    metadata, sources, units, quality = validate_csv(payload, city, year)
    expected = {
        "original_metadata_header": metadata, "upstream_sources": sources,
        "original_parameter_units": units, "data_quality": quality,
        "observations": quality["observations"],
    }
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValidationError("Existing CSV provenance or quality fields do not match the manifest")
    if record.get("request_url") != request_url(city, year):
        raise ValidationError("Manifest request does not match the acquisition configuration")


def acquire(session, path, city, year, records, key):
    url = request_url(city, year)
    payload, headers, status = fetch(session, url)
    acquired_at = now().isoformat()
    header, sources, units, quality = validate_csv(payload, city, year)
    latitude, longitude, local_timezone = LOCATIONS[city]
    record = {
        "location": city, "latitude": float(latitude), "longitude": float(longitude),
        "iana_timezone": local_timezone, "start_date": f"{year}-01-01",
        "end_date": f"{year}-12-31", "time_standard": "UTC", "community": "RE",
        "parameters": list(PARAMETERS), "request_url": url,
        "acquisition_timestamp_utc": acquired_at, "http_status": status,
        "service_version": record_version(
            header, headers, ("x-api-version", "x-power-api-version", "x-service-version"),
            r"^(?:NASA POWER )?(?:Hourly API|API|Service)\s+version\s*:?\s*(\S+)",
        ),
        "data_release_version": record_version(
            header, headers, ("x-data-release-version", "x-power-data-version", "x-data-version"),
            r"^(?:NASA POWER )?(?:Data Release(?: Version)?|Data Version)\s*:?\s*(\S+)",
        ),
        "upstream_sources": sources, "original_parameter_units": units,
        "original_metadata_header": header, "relative_file_path": key,
        "file_size_bytes": len(payload), "sha256": sha256(payload),
        "observations": quality["observations"], "data_quality": quality,
    }
    # Record provenance first. An interruption before CSV publication leaves an
    # entry with a missing file, which the next acquisition can safely retry.
    records[key] = record
    save_manifest(records)
    atomic_write(path, payload)
    verify_file(path, record, city, year)


def save_manifest(records):
    save_json(MANIFEST, {
        "provider": "NASA Langley Research Center POWER",
        "product": "NASA POWER Hourly Point analysis-ready data",
        "license": "Creative Commons Attribution 4.0 International",
        "license_url": LICENSE,
        "license_evidence_url": "https://registry.opendata.aws/nasa-power/",
        "references_url": "https://power.larc.nasa.gov/docs/referencing/",
        "documentation_url": "https://power.larc.nasa.gov/docs/services/api/temporal/hourly/",
        "downloads": dict(sorted(records.items())),
    })


def make_report(verified, downloaded, skipped, failures, mode, unattempted):
    records = list(verified.values())
    per_location = dict.fromkeys(LOCATIONS, 0)
    per_year = dict.fromkeys(YEARS, 0)
    value_fields = (
        "blank_values", "missing_indicators", "non_numeric_values",
        "physically_questionable_values",
    )
    sums = {field: Counter(dict.fromkeys(PARAMETERS, 0)) for field in value_fields}
    units = {parameter: set() for parameter in PARAMETERS}
    schemas = set()
    source_variants = {parameter: set() for parameter in PARAMETERS}
    for record in records:
        per_location[record["location"]] += record["observations"]
        per_year[int(record["start_date"][:4])] += record["observations"]
        for field in value_fields:
            sums[field].update(record["data_quality"][field])
        for parameter in PARAMETERS:
            units[parameter].add(record["original_parameter_units"][parameter])
            source_variants[parameter].add(record["upstream_sources"][parameter])
        schemas.add(tuple(record["data_quality"]["columns"]))
    qualities = [record["data_quality"] for record in records]
    rejected = [item["data_quality"] for item in failures.values() if item.get("data_quality")]
    return {
        "generated_at_utc": now().isoformat(), "mode": mode,
        "total_requested_downloads": len(TARGETS), "successful_downloads": downloaded,
        "failed_downloads": len(failures), "previously_verified_downloads_skipped": skipped,
        "verified_files": len(records), "not_checked_this_run": unattempted,
        "complete": len(records) == len(TARGETS) and not failures,
        "expected_observations_per_year_per_location": {year: expected_hours(year) for year in YEARS},
        "expected_observations": len(LOCATIONS) * sum(expected_hours(year) for year in YEARS),
        "actual_observations": sum(per_location.values()),
        "observations_per_location": per_location, "observations_per_year": per_year,
        "total_file_size_bytes": sum(record["file_size_bytes"] for record in records),
        "missing_values": {
            parameter: sums["blank_values"][parameter] + sums["missing_indicators"][parameter]
            for parameter in PARAMETERS
        },
        **sums,
        "duplicate_timestamps": sum(q["duplicate_timestamps"] for q in qualities + rejected),
        "missing_hourly_intervals": sum(q["missing_hourly_intervals"] for q in qualities + rejected),
        "units_consistent": all(len(values) == 1 for values in units.values()) if records else None,
        "observed_units": {key: sorted(values) for key, values in units.items()},
        "observed_column_orders": sorted(schemas),
        "observed_upstream_descriptions": {key: sorted(values) for key, values in source_variants.items()},
        "licensing": {"status": "verified at the POWER product level", "license_url": LICENSE},
        "metadata_status": {
            "validated_headers": len(records),
            "unrecorded_service_versions": sum(r["service_version"] == UNRECORDED for r in records),
            "unrecorded_data_release_versions": sum(r["data_release_version"] == UNRECORDED for r in records),
        },
        "outstanding_data_quality_concerns": [
            path for path, record in verified.items()
            if any(sum(record["data_quality"][field].values()) for field in value_fields)
        ],
        "failures": failures,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--initial-only", action="store_true", help="Acquire and verify only Hyderabad 2023")
    group.add_argument("--verify-only", action="store_true", help="Recheck all canonical files without network access")
    args = parser.parse_args()
    mode = "initial" if args.initial_only else "verify" if args.verify_only else "acquire"
    targets = (INITIAL,) if args.initial_only else TARGETS
    records = json.loads(MANIFEST.read_text(encoding="utf-8"))["downloads"] if MANIFEST.exists() else {}
    if not MANIFEST.exists():
        save_manifest(records)
    verified = {}
    failures = {}
    downloaded = skipped = 0
    attempted_network = False
    with requests.Session() as session:
        session.headers["User-Agent"] = "Solar-Radiation-Prediction/1.0 (NASA POWER data acquisition)"
        for index, (city, year) in enumerate(targets, 1):
            path = DATA / "raw" / city / f"{year}.csv"
            key = path.relative_to(ROOT).as_posix()
            print(f"[{index}/{len(targets)}] {city} {year}", flush=True)
            try:
                if path.exists():
                    if key not in records:
                        raise ValidationError("Existing CSV has no manifest record; file left intact")
                    verify_file(path, records[key], city, year)
                    skipped += 1
                    print("  Verified existing CSV.", flush=True)
                elif args.verify_only:
                    raise ValidationError("Canonical CSV is missing")
                else:
                    if attempted_network:
                        time.sleep(REQUEST_DELAY)
                    attempted_network = True
                    acquire(session, path, city, year, records, key)
                    downloaded += 1
                    print(f"  Saved and verified {records[key]['observations']:,} observations.", flush=True)
                verified[key] = records[key]
            except (OSError, ValueError, csv.Error, requests.RequestException) as error:
                failures[key] = {"error": str(error)}
                if getattr(error, "quality", None) is not None:
                    failures[key]["data_quality"] = error.quality
                print(f"  FAILED: {error}", flush=True)
                if isinstance(error, RetryWindowError) or ((city, year) == INITIAL and not args.verify_only):
                    break
    report = make_report(verified, downloaded, skipped, failures, mode,
                         len(TARGETS) - len(verified) - len(failures))
    # Keep the acquisition run's download counters when performing a later offline audit.
    if args.verify_only and REPORT.exists():
        previous = json.loads(REPORT.read_text(encoding="utf-8"))
        previous["final_verification"] = report
        save_json(REPORT, previous)
    else:
        save_json(REPORT, report)
    print(f"{downloaded} downloaded, {skipped} verified existing, {len(failures)} failed, "
          f"{report['actual_observations']:,} verified observations.", flush=True)
    return int(bool(failures) or len(verified) != len(targets))


if __name__ == "__main__":
    raise SystemExit(main())
