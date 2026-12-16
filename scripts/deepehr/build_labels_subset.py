"""Run HarmoICU's Stage2 label builder on a subset of databases.

DeepEHR's `build_stage2_all_labels.py` assumes all eight source databases are
present. We pretrain on MIMIC-IV only (and later add others), so this wrapper
narrows its database list without editing the third-party file.

Usage (from DeepEHR/HarmoICU):
    python <this file> --dbs MIMIC4 -- --stage1-root ... --registry ... --input-root ... --out ...
"""

import argparse
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--dbs", nargs="+", required=True)
ours, rest = ap.parse_known_args()
rest = [a for a in rest if a != "--"]

sys.path.insert(0, ".")
import build_stage2_all_labels as labels  # noqa: E402

labels.DBS = tuple(ours.dbs)
labels.DEFAULT_RX_SOURCES = tuple(db for db in labels.DEFAULT_RX_SOURCES if db in ours.dbs)
sys.argv = ["build_stage2_all_labels.py", *rest, "--med-sources", *labels.DEFAULT_RX_SOURCES]
labels.main()
