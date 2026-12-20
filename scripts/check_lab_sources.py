"""Data check: lab sources and copies in a HarmoICU Stage1 build.

MIMIC-IV records many lab results twice (labevents and a nurse-charted copy in
chartevents), and some labs (paO2, troponin T) come only from chartevents. This
prints, for the analysis-plan labs in the first 48 h of each ICU stay: events by
source table, the share of chart rows that copy a lab row, and tests per
patient-day counted three ways. Output is one aggregate table, no patient rows:
results/data_check/<run>_<db>_lab_sources.csv

    python scripts/check_lab_sources.py --run mimic4 --db MIMIC4
    python scripts/check_lab_sources.py --run eicu --db eICU
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from poh.config import get_paths, project_root  # noqa: E402
from poh.labsources import lab_sources  # noqa: E402
from poh.stress import DISCRETIONARY_LABS, ROUTINE_LABS  # noqa: E402

PLAN_LABS = tuple(DISCRETIONARY_LABS) + tuple(ROUTINE_LABS)


def load(stage1_db_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    meta = pd.read_csv(stage1_db_dir / "Audit" / "cohort_metadata_NOT_INPUT.csv", low_memory=False)
    stays = pd.DataFrame(
        {"stay_id": meta["STAY"].astype(str), "los_hours": pd.to_numeric(meta["LOS_HOURS"], errors="coerce")}
    )
    obs = pd.read_parquet(
        stage1_db_dir / "Input" / "observations.parquet",
        columns=["STAY", "HOURS", "NAME", "VALUE", "SOURCE_TABLE", "SOURCE_ID"],
        filters=[("NAME", "in", list(PLAN_LABS))],
    )
    ev = pd.DataFrame(
        {
            "stay_id": obs["STAY"].astype(str),
            "lab": obs["NAME"],
            "t_hours": obs["HOURS"].astype(float),
            "value": pd.to_numeric(obs["VALUE"], errors="coerce"),
            "source": obs["SOURCE_TABLE"].astype(str).str.upper(),
            "source_id": obs["SOURCE_ID"].astype(str),
        }
    )
    return ev, stays


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="pipeline run name, e.g. mimic4")
    ap.add_argument("--db", default="MIMIC4", help="Stage1data subfolder: MIMIC4 or eICU")
    args = ap.parse_args()

    ev, stays = load(get_paths().work("deepehr", args.run) / "Stage1data" / args.db)
    table = lab_sources(ev, stays)
    out = project_root() / "results" / "data_check"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"{args.run}_{args.db}_lab_sources.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.drop(columns="top_source_ids"))
    missing = sorted(set(PLAN_LABS) - set(table.index))
    if missing:
        print("Plan labs with no events:", ", ".join(missing))


if __name__ == "__main__":
    main()
