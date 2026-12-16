"""Run HarmoICU's final packager, skipping label tasks that came out empty.

On small builds (the MIMIC-IV demo) some tasks have no classes at all, e.g. no
procedure after 48 h. The packager treats that as an error. This wrapper drops
such tasks from its task list without editing the third-party file. On full
MIMIC-IV nothing is dropped.

Usage (from DeepEHR/HarmoICU):
    python <this file> --stage2-root ... --out ...
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, ".")
import build_stage2_dataset as pkg  # noqa: E402

args = sys.argv[1:]
root = Path(args[args.index("--stage2-root") + 1]) if "--stage2-root" in args else Path("Stage2data")
for task, filename in list(pkg.TASKS.items()):
    path = root / "LABEL" / filename
    if task in pkg.TARGET_TASKS or not path.exists():
        continue
    cols = pd.read_csv(path, nrows=0).columns
    if not [c for c in cols if c not in ("SAMPLE_ID", "SPLIT", "SOURCE_DB")]:
        print(f"[subset] dropping empty task {task} ({filename})")
        del pkg.TASKS[task]

sys.argv = ["build_stage2_dataset.py", *args]
pkg.main()
