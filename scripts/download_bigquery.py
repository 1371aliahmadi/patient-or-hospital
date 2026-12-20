"""Download MIMIC-IV and eICU from PhysioNet's copy on Google BigQuery.

Why: PhysioNet serves credentialed files from its own servers, which can be very
slow for multi-GB files. PhysioNet also hosts the same tables on BigQuery
(project `physionet-data`), and Google's servers are fast. This script copies
those tables to POH_DATA_ROOT in the same layout as a normal download, so the
rest of the pipeline cannot tell the difference:

    <POH_DATA_ROOT>/mimiciv-3.1/hosp/labevents.csv.gz
    <POH_DATA_ROOT>/eicu-crd-2.0/nurseCharting.csv.gz

One-time setup (no credit card needed; the BigQuery sandbox is free):
  1. PhysioNet -> Settings -> Emails: add and verify a Google (Gmail) address.
  2. MIMIC-IV and eICU project pages, bottom: "Request access using Google BigQuery".
  3. https://console.cloud.google.com/bigquery with that Google account: create a
     project (the sandbox). Note its project ID, e.g. poh-sandbox-123456.
  4. pip install -e ".[bigquery]"

Then:
    python scripts/download_bigquery.py mimic4 --project poh-sandbox-123456 --replace-existing
    python scripts/download_bigquery.py eicu --project poh-sandbox-123456 --only nurseCharting vitalPeriodic

The first run opens your browser once to sign in to Google. Tables are read with
the free tabledata API (or the faster Storage Read API when the project allows it)
and never run a query, so the sandbox's monthly query allowance is not used.

Safety:
* a table is first written to <name>.csv.gz.bq-part and renamed only when its row
  count matches BigQuery's, so a half-written file never looks complete;
* finished tables are recorded in _bigquery_manifest.json and skipped on rerun;
* a file that already exists (e.g. from a normal PhysioNet download) is kept
  unless you name it with --only or pass --replace-existing (replaces files this
  script did not write, keeps its own finished ones; use it when an earlier
  PhysioNet download may have left half-finished files) or --overwrite.
Stop the PhysioNet download of the same dataset before running this.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from poh.config import check_outside_project, get_paths  # noqa: E402

BQ_PROJECT = "physionet-data"

# name -> list of (BigQuery dataset, subfolder in the local layout)
SOURCES: dict[str, list[tuple[str, str]]] = {
    "mimic4": [("mimiciv_3_1_hosp", "hosp"), ("mimiciv_3_1_icu", "icu")],
    "eicu": [("eicu_crd", "")],
}

# BigQuery lower-cases eICU table names; the CSV files on PhysioNet are camelCase.
EICU_FILE_NAMES = [
    "admissionDrug", "admissionDx", "allergy", "apacheApsVar", "apachePatientResult", "apachePredVar",
    "carePlanCareProvider", "carePlanEOL", "carePlanGeneral", "carePlanGoal", "carePlanInfectiousDisease",
    "customLab", "diagnosis", "hospital", "infusionDrug", "intakeOutput", "lab", "medication", "microLab",
    "note", "nurseAssessment", "nurseCare", "nurseCharting", "pastHistory", "patient", "physicalExam",
    "respiratoryCare", "respiratoryCharting", "treatment", "vitalAperiodic", "vitalPeriodic",
]  # fmt: skip
EICU_CASE = {n.lower(): n for n in EICU_FILE_NAMES}

SCOPES = ["https://www.googleapis.com/auth/bigquery"]


def file_name(dataset: str, table: str) -> str:
    """Local CSV name for a BigQuery table, matching PhysioNet's file names."""
    base = EICU_CASE.get(table.lower(), table) if dataset.startswith("eicu") else table
    return f"{base}.csv.gz"


def wanted(table: str, only: list[str] | None) -> bool:
    return only is None or table.lower() in {o.lower().removesuffix(".csv.gz") for o in only}


def format_timestamps(col):
    """Timestamp column -> 'YYYY-MM-DD HH:MM:SS' strings, nulls kept.

    Done with NumPy on the raw integer values, not Arrow's strftime: Arrow needs a
    time-zone database for that on Windows, which most machines don't have. Values
    are wall-clock times as stored (BigQuery TIMESTAMP columns are UTC)."""
    import numpy as np
    import pyarrow as pa

    unit = col.type.unit
    ints = col.cast(pa.int64())  # raw ticks since 1970; no time-zone lookup
    mask = ints.is_null().to_numpy(zero_copy_only=False)
    ticks = ints.fill_null(0).to_numpy(zero_copy_only=False)
    secs = ticks.astype(f"datetime64[{unit}]").astype("datetime64[s]")
    text = np.char.replace(np.datetime_as_string(secs, unit="s"), "T", " ")
    return pa.array(text, type=pa.string(), mask=mask)


def format_batch(batch):
    """Make a BigQuery Arrow batch print like PhysioNet's CSV: timestamps without
    fractional seconds or time zone, everything else unchanged."""
    import pyarrow as pa

    cols = []
    for col, field in zip(batch.columns, batch.schema, strict=True):
        if pa.types.is_timestamp(field.type):
            col = format_timestamps(col)
        cols.append(col)
    names = [f.name for f in batch.schema]
    return pa.RecordBatch.from_arrays(cols, names=names)


def csv_writer(sink, schema):
    """CSV writer that quotes only where needed, like PhysioNet's files."""
    import pyarrow.csv as pacsv

    try:  # quoting_header needs a recent pyarrow; older ones quote the header, which readers accept too
        opts = pacsv.WriteOptions(quoting_style="needed", quoting_header="none")
    except TypeError:
        opts = pacsv.WriteOptions(quoting_style="needed")
    return pacsv.CSVWriter(sink, schema, write_options=opts)


def credentials():
    try:
        import pydata_google_auth
    except ImportError as e:
        raise SystemExit('Install the BigQuery extras first:  pip install -e ".[bigquery]"') from e
    return pydata_google_auth.get_user_credentials(SCOPES, use_local_webserver=True)


def storage_client(creds):
    """Storage Read API client if installed; it is much faster than tabledata.list."""
    try:
        from google.cloud import bigquery_storage

        return bigquery_storage.BigQueryReadClient(credentials=creds)
    except Exception:  # not installed or not usable
        return None


def export_table(client, bqs, table_id: str, dest: Path) -> int:
    """Stream one BigQuery table into dest (gzip CSV). Returns rows written."""
    import pyarrow as pa

    table = client.get_table(table_id)
    total = table.num_rows
    part = dest.with_name(dest.name + ".bq-part")
    part.parent.mkdir(parents=True, exist_ok=True)

    def batches(use_storage: bool):
        rows = client.list_rows(table)
        return rows.to_arrow_iterable(bqstorage_client=bqs if use_storage else None)

    for use_storage in [True, False] if bqs is not None else [False]:
        written, t0, last = 0, time.time(), 0.0
        try:
            with pa.CompressedOutputStream(str(part), "gzip") as raw:
                writer = None
                for batch in batches(use_storage):
                    batch = format_batch(batch)
                    if writer is None:
                        writer = csv_writer(raw, batch.schema)
                    writer.write_batch(batch)
                    written += batch.num_rows
                    if time.time() - last > 10:
                        last = time.time()
                        rate = written / max(last - t0, 1e-9)
                        pct = 100 * written / total if total else 100
                        print(f"    {written:,}/{total:,} rows ({pct:.1f}%), {rate:,.0f} rows/s", flush=True)
                if writer is None:  # empty table: header only
                    csv_writer(raw, pa.schema([pa.field(f.name, pa.string()) for f in table.schema])).close()
                else:
                    writer.close()
            break
        except Exception as e:  # Storage API refused (e.g. no billing in the sandbox): fall back once
            if use_storage:
                print(f"    Storage Read API failed ({type(e).__name__}: {str(e)[:120]}); using the standard API.")
                part.unlink(missing_ok=True)
                continue
            raise
    if written != total:
        raise RuntimeError(f"{table_id}: wrote {written:,} rows but BigQuery has {total:,}; keeping {part.name}")
    part.replace(dest)
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=list(SOURCES))
    ap.add_argument("--project", required=True, help="your own Google Cloud project ID (the BigQuery sandbox)")
    ap.add_argument("--only", nargs="+", help="only these tables, e.g. nurseCharting vitalPeriodic (case-insensitive)")
    ap.add_argument("--overwrite", action="store_true", help="replace every file, even ones this script finished")
    ap.add_argument(
        "--replace-existing",
        action="store_true",
        help="replace files this script did not write (e.g. half-finished PhysioNet downloads); keep finished ones",
    )
    ap.add_argument("--list", action="store_true", help="only list the tables and their sizes")
    args = ap.parse_args()

    from google.cloud import bigquery

    paths = get_paths()
    check_outside_project(paths)
    root = paths.dataset(args.dataset)
    manifest_path = root / "_bigquery_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    creds = credentials()
    client = bigquery.Client(project=args.project, credentials=creds)
    bqs = None if args.list else storage_client(creds)
    print(f"[bigquery] {args.dataset} -> {root}")

    from google.api_core.exceptions import BadRequest, Forbidden, NotFound

    def tables_of(bq_dataset: str):
        try:
            return list(client.list_tables(f"{BQ_PROJECT}.{bq_dataset}"))
        except (Forbidden, NotFound) as e:
            raise SystemExit(
                f"[bigquery] No access to {BQ_PROJECT}.{bq_dataset}.\n"
                "  1. PhysioNet -> Settings -> Emails: add and verify the Google account you signed in with.\n"
                "  2. On the dataset's PhysioNet page, under Files: 'Request access using Google BigQuery'.\n"
                "  3. Wait a few minutes, then try again. To sign in with another Google account, delete\n"
                "     the saved login in %APPDATA%\\pydata (Windows) or ~/.config/pydata.\n"
                f"  ({type(e).__name__}: {e.message if hasattr(e, 'message') else e})"
            ) from None
        except BadRequest as e:
            raise SystemExit(
                f"[bigquery] Google rejected the project '{args.project}'. Use your own project ID from "
                f"https://console.cloud.google.com/bigquery (top of the page).  ({e})"
            ) from None

    failed = []
    for bq_dataset, sub in SOURCES[args.dataset]:
        for item in tables_of(bq_dataset):
            table = item.table_id
            if not wanted(table, args.only):
                continue
            table_id = f"{BQ_PROJECT}.{bq_dataset}.{table}"
            rel = f"{sub}/{file_name(bq_dataset, table)}" if sub else file_name(bq_dataset, table)
            dest = root / rel
            if args.list:
                t = client.get_table(table_id)
                print(f"  {rel:45s} {t.num_rows:>14,} rows  {t.num_bytes / 1e9:7.2f} GB in BigQuery")
                continue
            named = args.only is not None
            if rel in manifest and dest.exists() and not args.overwrite:
                print(f"  {rel}: done earlier, skipping")
                continue
            if dest.exists() and not (args.overwrite or named or args.replace_existing):
                print(f"  {rel}: already on disk (not from BigQuery), keeping it; use --replace-existing to replace")
                continue
            print(f"  {rel}: downloading", flush=True)
            try:
                n = export_table(client, bqs, table_id, dest)
            except Exception as e:
                print(f"  {rel}: FAILED ({e}); rerun the same command to retry this table")
                failed.append(rel)
                continue
            manifest[rel] = {
                "source": table_id,
                "rows": n,
                "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            manifest_path.write_text(json.dumps(manifest, indent=2))
            print(f"  {rel}: {n:,} rows")
    if failed:
        raise SystemExit(f"[bigquery] {len(failed)} table(s) failed: {', '.join(failed)}. Rerun to retry.")
    if not args.list:
        print("[bigquery] done. Check with:  python -m poh.config")


if __name__ == "__main__":
    main()
