# Deviations from the analysis plan

Every change to `docs/analysis_plan.md` after it was frozen goes here, with a date and a reason. The paper reports this list.

| Date | Section | Change | Reason |
|---|---|---|---|
| 2026-12-16 | H1, H4, new section 4 | H1 adds 0.01 tests/day to P10 and P90; H4 states how residual variance is handled; added the code section. | Found while writing the test code: P10 is 0 for troponin in the demo, so log(P90/P10) was undefined. No full-data result existed yet. |
| 2026-12-17 | H2, H3, new H2b, section 1, 5, 6 | H2 and H3 use removal-only replay and |Δ logit| with 5 seeds; added H2b (discretionary vs routine labs, Holm family); H4 reported as a joint-hypothesis test; densified replay, severity-banded replay and worst realistic shift added as exploratory. | Novelty check (`docs/novelty_check_2026-12-17.md`): densifying cannot add a lab a stay never had and invents smooth values; |Δ risk| on the probability scale hides change near 0 and 1; Shahin et al. 2026 (arXiv:2611.11726) show cross-site performance links cannot separate physiology from ordering, and that universally ordered tests remove the ordering signal. No full-data result existed yet; only the eICU demo had been seen. |
| 2026-12-17 | H2, H2b (implementation) | The replay uses HarmoICU's lab names. INR has no event in DeepEHR's 226-event vocabulary, so the discretionary group in the replay has five labs (troponin I and T both count as troponin). H1 still uses all 15 eICU labs. | Found while writing the H2b code. No full-data result existed yet. |
