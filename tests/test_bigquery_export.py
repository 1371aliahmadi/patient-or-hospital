import importlib.util
from datetime import datetime
from pathlib import Path

import pyarrow as pa

_path = Path(__file__).resolve().parents[1] / "scripts" / "download_bigquery.py"
_spec = importlib.util.spec_from_file_location("download_bigquery", _path)
bq = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bq)


def test_file_names_match_physionet():
    assert bq.file_name("eicu_crd", "nursecharting") == "nurseCharting.csv.gz"
    assert bq.file_name("eicu_crd", "apachepatientresult") == "apachePatientResult.csv.gz"
    assert bq.file_name("mimiciv_3_1_icu", "chartevents") == "chartevents.csv.gz"


def test_only_is_case_insensitive():
    assert bq.wanted("nursecharting", ["nurseCharting"])
    assert bq.wanted("lab", ["lab.csv.gz"])
    assert not bq.wanted("lab", ["labevents"])
    assert bq.wanted("anything", None)


def test_timestamp_formatting_needs_no_timezone_database():
    col = pa.array([datetime(2180, 7, 23, 14, 0, 5, 999999), None, datetime(2110, 1, 1)], pa.timestamp("us", tz="UTC"))
    assert bq.format_timestamps(col).to_pylist() == ["2180-07-23 14:00:05", None, "2110-01-01 00:00:00"]
    col_ns = pa.array([datetime(2180, 7, 23, 14, 0, 5)], pa.timestamp("ns"))
    assert bq.format_timestamps(col_ns).to_pylist() == ["2180-07-23 14:00:05"]


def test_timestamps_print_like_physionet(tmp_path):
    ts = [datetime(2180, 7, 23, 14, 0, 5), None]
    batch = pa.RecordBatch.from_arrays(
        [
            pa.array([1, None], pa.int64()),
            pa.array(ts, pa.timestamp("us")),
            pa.array(ts, pa.timestamp("us", tz="UTC")),
            pa.array([7.4, None]),
        ],
        names=["stay_id", "charttime", "storetime", "valuenum"],
    )
    out = tmp_path / "t.csv.gz"
    with pa.CompressedOutputStream(str(out), "gzip") as raw:
        b = bq.format_batch(batch)
        w = bq.csv_writer(raw, b.schema)
        w.write_batch(b)
        w.close()
    import gzip

    lines = gzip.open(out, "rt").read().splitlines()
    assert lines[0].replace('"', "") == "stay_id,charttime,storetime,valuenum"
    # text may be quoted (CSV readers treat "x" and x the same); the values must match
    assert lines[1].replace('"', "") == "1,2180-07-23 14:00:05,2180-07-23 14:00:05,7.4"
    assert lines[2] == ",,,"
