# Deviations from the analysis plan

Every change to `docs/analysis_plan.md` after it was frozen goes here, with a date and a reason. The paper reports this list.

| Date | Section | Change | Reason |
|---|---|---|---|
| 2026-12-16 | H1, H4, new section 4 | H1 adds 0.01 tests/day to P10 and P90; H4 states how residual variance is handled; added the code section. | Found while writing the test code: P10 is 0 for troponin in the demo, so log(P90/P10) was undefined. No full-data result existed yet. |
