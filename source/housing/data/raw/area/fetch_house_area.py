"""Fetch sale-year Cook County Assessor building square footage for detached houses.

python fetch_house_area.py --transactions /path/to/detached_sales.csv
An input CSV must contain pin and year. If class is present, select detached classes.
Use --refresh to replace the archived API extract when a new snapshot is intended.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
import io
import json
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import subprocess
import tempfile
import urllib.parse

ROOT = Path(__file__).resolve().parent
API = "https://datacatalog.cookcountyil.gov/resource/x54s-btds.csv"
FIELDS = ["pin", "year", "card", "class", "char_bldg_sf", "pin_is_multicard",
          "pin_num_cards", "tieback_key_pin", "tieback_proration_rate",
          "card_proration_rate", "char_use"]
DETACHED = {str(i) for i in range(202, 210)} | {"234", "278"}
LIMIT = 5000


def parse_keys(transactions):
    keys = set()
    with transactions.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if "class" in row and row["class"] not in DETACHED:
                continue
            pin, year = row["pin"], row["year"]
            if year not in {"2022", "2023", "2024", "2025"} or not re.fullmatch(r"[0-9]{14}", pin):
                raise ValueError(f"Invalid input key {pin!r}, {year!r}")
            keys.add((pin, year))
    if not keys:
        raise ValueError("No eligible detached house PIN-year keys")
    return keys


def get_batch(task):
    year, pins = task
    where = "year='" + year + "' and pin in (" + ",".join("'" + p + "'" for p in pins) + ")"
    query = {"$select": ",".join(FIELDS), "$where": where, "$limit": LIMIT, "$order": "pin,card"}
    url = API + "?" + urllib.parse.urlencode(query)
    output = subprocess.check_output(["curl", "--fail", "--silent", "--show-error", "--location",
                                      "--max-time", "70", "--retry", "3", "--retry-all-errors", url])
    reader = csv.DictReader(io.StringIO(output.decode("utf-8")))
    if reader.fieldnames != FIELDS:
        raise ValueError(f"Unexpected official column names: {reader.fieldnames}")
    records = list(reader)
    if len(records) >= LIMIT:
        raise ValueError("Response may be truncated. Reduce batch size.")
    requested = set(pins)
    # Socrata exports the numeric tax year as either "2024" or "2024.0".
    if any(row["pin"] not in requested or row["year"] not in {year, year + ".0"} for row in records):
        raise ValueError(f"Response included a non-requested property or tax year in {year}.")
    return records


def fetch(keys):
    pairs = defaultdict(list)
    for pin, year in sorted(keys):
        pairs[year].append(pin)
    tasks = [(year, pins[start:start + 240]) for year, pins in sorted(pairs.items())
             for start in range(0, len(pins), 240)]
    result = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for completed, batch in enumerate(pool.map(get_batch, tasks), 1):
            result.extend(batch)
            if completed % 25 == 0 or completed == len(tasks):
                print(f"{completed}/{len(tasks)} batches, {len(result)} records", flush=True)
    return result


def source_status(group):
    # One complete, unambiguous building per identified detached dwelling on a sale document.
    # Multiple cards are excluded from the unit-price sample. Sale totals still count.
    if not group:
        return "", "no_sale_year_record", 0
    unique = {tuple(row[field] for field in FIELDS) for row in group}
    records = [dict(zip(FIELDS, fields)) for fields in unique]
    cards = {row["card"] for row in records}
    if len(records) != len(cards):
        return "", "conflicting_card_records", len(cards)
    if len(cards) != 1:
        return "", "multiple_buildings", len(cards)
    row = records[0]
    if not row["card"] or row["pin_is_multicard"] != "false" or row["pin_num_cards"] not in {"1", "1.0"}:
        return "", "ambiguous_building_count", 1
    if row["class"] not in DETACHED or row["char_use"] != "Single-Family":
        return "", "area_class_or_use_disagrees", 1
    if row["tieback_key_pin"] not in {"", row["pin"]} or row["tieback_proration_rate"] not in {"1", "1.0"}:
        return "", "split_or_unknown_pin_proration", 1
    try:
        sf = float(row["char_bldg_sf"])
    except (TypeError, ValueError):
        sf = 0
    if not (0 < sf < float("inf")):
        return "", "missing_or_nonpositive_sqft", 1
    return format(sf, ".12g"), "matched", 1


def write_csv_atomic(path, fields, rows, zipped=False):
    fd, tmpname = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    os.close(fd)
    temporary = Path(tmpname)
    try:
        opener = gzip.open if zipped else open
        with opener(temporary, "wt", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def key_digest(keys):
    content = "\n".join(f"{p},{y}" for p, y in sorted(keys))
    return hashlib.sha256(content.encode()).hexdigest()


def previous_source(keys):
    # Reuse valid positive and negative lookups only if their entire key set
    # matches the request identifier of the accompanying immutable raw archive.
    old = ROOT / "house_area_pin_year.csv"
    if not old.exists():
        return set(), []
    with old.open(encoding="utf-8", newline="") as stream:
        old_keys = {(r["pin"], r["year"]) for r in csv.DictReader(stream)}
    archive = ROOT / ("house_improvements_" + key_digest(old_keys)[:12] + ".csv.gz")
    if not archive.exists():
        return set(), []
    with gzip.open(archive, "rt", encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if (r["pin"], str(int(float(r["year"])))) in keys]
    return keys & old_keys, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transactions", type=Path, required=True)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    keys = parse_keys(args.transactions)
    digest = key_digest(keys)
    archive = ROOT / ("house_improvements_" + digest[:12] + ".csv.gz")
    if archive.exists() and not args.refresh:
        with gzip.open(archive, "rt", encoding="utf-8", newline="") as stream:
            records = list(csv.DictReader(stream))
    else:
        known, records = (set(), []) if args.refresh else previous_source(keys)
        missing = keys - known
        print(f"Reusing {len(known):,} keys, querying {len(missing):,} new keys", flush=True)
        records.extend(fetch(missing))
        records.sort(key=lambda r: (r["year"], r["pin"], r["card"]))
        write_csv_atomic(archive, FIELDS, records, zipped=True)
    grouped = defaultdict(list)
    for row in records:
        grouped[row["pin"], str(int(float(row["year"])))].append(row)
    out = []
    for pin, year in sorted(keys):
        sqft, status, cards = source_status(grouped[pin, year])
        out.append(dict(pin=pin, year=year, area_sqft=sqft, area_status=status, source_cards=cards))
    write_csv_atomic(ROOT / "house_area_pin_year.csv",
                     ["pin", "year", "area_sqft", "area_status", "source_cards"], out)
    metadata = {
        "dataset": "https://datacatalog.cookcountyil.gov/d/x54s-btds",
        "dictionary": "https://datacatalog.cookcountyil.gov/api/views/x54s-btds/columns.json",
        "api": API, "source_rows_updated_at_utc_when_first_acquired": "2026-11-15T16:37:18Z",
        "archived_extract_last_written_utc": datetime.fromtimestamp(archive.stat().st_mtime, timezone.utc).isoformat(),
        "source_archive": archive.name, "source_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "request_keyset_sha256": digest, "requested_pin_years": len(keys), "official_rows_returned": len(records),
        "requested_fields": FIELDS, "area_measure": "char_bldg_sf = exterior-measured building area (square feet)",
        "coverage": "Sale-year tax records for detached-sale PINs in the supplied transaction list. The file house_area_pin_year.csv also includes negative lookups.",
        "area_eligibility": "Keep one complete Single-Family card in a detached class, unprorated across parcels, with positive finite building square feet. All candidate sales retained in counts; only eligible areas used for unit-price analytics.",
        "status_counts": dict(Counter(row["area_status"] for row in out))
    }
    (ROOT / "house_area_source.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print("Raw source", API, archive.name, "records", len(records), "requested PIN-years", len(keys))
    print(Counter(row["area_status"] for row in out))


if __name__ == "__main__":
    main()
