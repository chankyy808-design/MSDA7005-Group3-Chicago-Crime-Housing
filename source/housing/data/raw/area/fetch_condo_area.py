"""Refresh the official, sale-year condo unit characteristic extract.

python fetch_condo_area.py --sales "Assessor_-_Parcel_Sales_20261125.csv"
Accepts an original county sales CSV or ZIP and needs only Python 3 and curl.
"""
import argparse
import csv
import gzip
import io
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode
from zipfile import ZipFile, is_zipfile

API = "https://datacatalog.cookcountyil.gov/resource/3r7i-mrz4.csv"
FIELDS = ["year", "pin", "class", "card", "char_unit_sf", "is_parking_space",
          "is_common_area", "cdu", "tieback_proration_rate", "char_building_sf", "char_building_pins",
          "char_building_non_units", "row_id"]
YEARS = tuple(range(2022, 2026))


@contextmanager
def open_sales(path):
    if is_zipfile(path):
        with ZipFile(path) as archive:
            members = [n for n in archive.namelist() if n.lower().endswith(".csv")
                       and "__MACOSX" not in n.split("/") and not Path(n).name.startswith("._")]
            if len(members) != 1:
                raise ValueError(f"Expected one sales CSV, found {members}")
            with archive.open(members[0]) as member, io.TextIOWrapper(
                    member, encoding="utf-8-sig", newline="") as stream:
                yield stream
    else:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield stream


def eligible_keys(sales):
    keys = set()
    with open_sales(sales) as stream:
        reader = csv.reader(stream)
        header = next(reader)
        pin, date_field, class_field = map(header.index, ["pin", "sale_date", "class"])
        for row in reader:
            if row[class_field] not in {"299", "399"}:
                continue
            match = re.search(r"\b(202[2-5])\b", row[date_field])
            if match:
                value = row[pin].replace("-", "").strip()
                if not re.fullmatch(r"[0-9]{1,14}", value):
                    raise ValueError(f"Unexpected condo sale PIN {value!r}")
                keys.add((match[1], value.zfill(14)))
    if not keys:
        raise ValueError("No 2022–2025 condominium sale keys in input file.")
    return keys


def fetch_year(year, directory):
    where = f"year = {year}"
    count_url = API + "?" + urlencode({"$select": "count(*) as n", "$where": where})
    query_url = API + "?" + urlencode({"$select": ",".join(FIELDS), "$where": where,
                                       "$limit": 1_000_000})
    curl = ["curl", "-fsSL", "--compressed", "--retry", "3", "--max-time", "600"]
    counts = subprocess.check_output([*curl, count_url], text=True)
    count = int(next(csv.DictReader(io.StringIO(counts)))["n"])
    if count >= 1_000_000:
        raise ValueError(f"API limit is smaller than the {year} result. Paginate the query.")
    target = directory / f"condos_{year}.csv"
    subprocess.run([*curl, "-o", str(target), query_url], check=True)
    return {"tax_year": year, "county_raw_rows": count, "url": query_url}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sales", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    keys = eligible_keys(args.sales)
    seen = set()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as scratch:
        temp = Path(scratch)
        with ThreadPoolExecutor(max_workers=4) as pool:
            queries = list(pool.map(lambda yr: fetch_year(yr, temp), YEARS))
        extract = temp / "condo_unit_characteristics.csv.gz"
        with gzip.open(extract, "wt", encoding="utf-8", newline="") as fout:
            writer = csv.writer(fout)
            writer.writerow(FIELDS)
            for query in queries:
                year = query["tax_year"]
                with (temp / f"condos_{year}.csv").open(encoding="utf-8", newline="") as fin:
                    reader = csv.reader(fin)
                    if next(reader) != FIELDS:
                        raise ValueError(f"Unexpected schema for {year}")
                    count = 0
                    for row in reader:
                        count += 1
                        if float(row[0]) != year:
                            raise ValueError(f"Unexpected year {row[0]!r}")
                        row[0], row[1] = str(year), row[1].strip().zfill(14)
                        key = (row[0], row[1])
                        if key in keys:
                            writer.writerow(row)
                            seen.add(key)
                    if count != query["county_raw_rows"]:
                        raise ValueError(f"Incomplete response for {year}: {count} rows")
        manifest = {
            "dataset": "https://datacatalog.cookcountyil.gov/d/3r7i-mrz4",
            "download_date": date.today().isoformat(), "fields": FIELDS,
            "population": "All county condominium characteristics matching any 299/399 "
                          "sale by 14-digit PIN and sale-date year, 2022–2025, including "
                          "single- and multi-PIN sales before cleaning. Original source "
                          "records, including missing values, retained.",
            "sale_source": args.sales.name, "queries": queries,
            "requested_pin_years": len(keys), "matched_pin_years": len(seen),
            "flag_semantics": {
                "char_unit_sf": "Condominium unit square feet, compiled from listings and other sources",
                "is_parking_space": "Parking/garage space or storage unit indicator",
                "is_common_area": "Building common area indicator",
                "cdu": "Condition, Desirability, and Utility code, not well maintained",
            },
        }
        metadata = temp / "condo_area_source.json"
        metadata.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        extract.replace(args.output_dir / extract.name)
        metadata.replace(args.output_dir / metadata.name)
    print(f"Matched {len(seen):,} of {len(keys):,} requested condominium PIN-years.")


if __name__ == "__main__":
    main()
