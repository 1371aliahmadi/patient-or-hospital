"""Run HarmoICU's Stage2 label builder on a subset of databases.

DeepEHR's `build_stage2_all_labels.py` assumes all eight source databases are
present. We pretrain on MIMIC-IV only (and later add others), so this wrapper
narrows its database list without editing the third-party file.

HarmoICU maps no procedures for eICU, so on an eICU-only build the procedure
task (D1) has no stays and the builder stops. Here that one task is left empty
instead; the packager then drops it (build_dataset_subset.py). Mortality and
the other tasks are unchanged.

Usage (from DeepEHR/HarmoICU):
    python <this file> --dbs MIMIC4 -- --stage1-root ... --registry ... --input-root ... --out ...
"""

import argparse
import sys

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--dbs", nargs="+", required=True)
ours, rest = ap.parse_known_args()
rest = [a for a in rest if a != "--"]

sys.path.insert(0, ".")
import build_stage2_all_labels as labels  # noqa: E402

_procedure_labels = labels.stage2_procedure_labels


def procedure_labels_or_empty(*args, **kwargs):
    try:
        return _procedure_labels(*args, **kwargs)
    except RuntimeError as e:
        if "No eligible D1 rows" not in str(e):
            raise
        print("[subset] no procedure stream in these databases; procedure task (D1) left empty", flush=True)
        return pd.DataFrame(columns=["SAMPLE_ID", "SPLIT", "SOURCE_DB"]), pd.DataFrame(), []


labels.stage2_procedure_labels = procedure_labels_or_empty
labels.DBS = tuple(ours.dbs)
labels.DEFAULT_RX_SOURCES = tuple(db for db in labels.DEFAULT_RX_SOURCES if db in ours.dbs)
sys.argv = ["build_stage2_all_labels.py", *rest, "--med-sources", *labels.DEFAULT_RX_SOURCES]
labels.main()
