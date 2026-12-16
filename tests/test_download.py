import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "download_physionet", Path(__file__).resolve().parents[1] / "scripts" / "download_physionet.py"
)
dl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dl)


def test_wanted_skips_sqlite_and_respects_only():
    ex = dl.DEFAULT_EXCLUDE
    assert not dl.wanted("sqlite/eicu_v2_0_1.sqlite3.gz", None, ex)
    assert dl.wanted("lab.csv.gz", None, ex)
    assert dl.wanted("hosp/labevents.csv.gz", ["hosp", "icu"], ex)
    assert not dl.wanted("note/discharge.csv.gz", ["hosp", "icu"], ex)
