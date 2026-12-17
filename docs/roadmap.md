# Roadmap

What's done, what's next, in order. Tick items off here as they finish (edit this file and commit).

Deadline to keep in mind: **Charité Translational Barriers Group student job closes 10 January 2027.**

## Done

- [x] Step 1 analysis: eICU demo ordering profiles (46 hospitals)
- [x] DeepEHR pipeline for single-database pretraining
- [x] Downloader (resume, parallel, only needed tables)
- [x] Analysis plan pre-registered in git (16 Dec), hypothesis code, paper skeleton
- [x] Novelty check, 17 Dec (`docs/novelty_check_2026-12-17.md`): still novel
- [x] Plan amendment 1 (17 Dec, before full data): removal-only replay, log-odds metric, H2b, H4 as joint-hypothesis test
- [x] Code for amendment 1: `stress.py`, `hypotheses.py`, `run_stress.py` (5 seeds, resumable), 33 tests passing

## Data (running in the background)

- [ ] Full eICU v2.0 (browser / downloader)
- [ ] MIMIC-IV v3.1 (browser; slow, only needed for step 9)
- [ ] Zigong v1.0
- [ ] Open demos: `python scripts\download_physionet.py eicu_demo mimic4_demo`

## Next, in order

1. [ ] **Data-check script.** On the demos: does MIMIC-IV paO2 come only from chartevents (so it drops out of the profile)? Are MIMIC-IV labs duplicated across labevents and chartevents? How long does one DeepEHR encoder run take? (About 600 runs are planned; cut hospitals or seeds now if too slow, logged in `docs/deviations.md`.)
2. [ ] **Charité application.** CV updated with this project, short cover letter, one figure, link to repo.
3. [ ] **OSF registration** of `docs/analysis_plan.md`, with an embargo. Add the link to the plan.
4. [ ] **Real-transfer script (H4).** Per-hospital AUROC with 1,000 bootstraps, calibration-in-the-large, ordering distance, covariates (APACHE IV predicted mortality, age, beds, teaching), feeds `h4_meta_regression`.
5. [ ] **Worst realistic ordering shift.** Bayesian optimisation over mixtures of hospital log-rate profiles, 60 evaluations; tested on a fake model first.
6. [ ] **Baselines.** LightGBM on summary features and a GRU from scratch, through H2 and H4 the same way.
7. [ ] **Severity-banded replay** (exploratory).
8. [ ] **Full eICU H1** as soon as eICU lands: `python scripts/explore_eicu_ordering.py --dataset eicu`. First real result.
9. [ ] **DeepEHR pretraining on MIMIC-IV**, then the stress test (H2, H2b, H3) and real transfer (H4, H5).
10. [ ] **Preprint** (TRIPOD+AI), re-run the novelty search the week it goes out.

## The OrderShift package

A pip-installable tool that the paper's experiments run on, so other groups can stress-test their own ICU models. Name `ordershift` is free on PyPI (checked 17 Dec 2026).

What goes in, taken from `src/poh/`:

- `profiles`: per-hospital ordering profiles (rates, share tested, clock time, distance)
- `replay`: removal-only and full replay, matched controls, lab groups (today's `stress.py`)
- `alarms`: thresholds for an alarm budget, robust threshold over scenarios
- `worst`: worst realistic shift search (step 5)
- One model interface: any function `score(events) -> risk per stay`, with adapters for DeepEHR and for a scikit-learn model on summary features. YAIB adapter later.

What stays in this repo: data loaders, the DeepEHR pipeline, hypothesis tests, the paper.

Steps:

- [ ] P1. Move the model-agnostic code into `src/ordershift/` with its own tests; `poh` imports from it. (After step 5, so the API is settled.)
- [ ] P2. A worked example on the open eICU demo with a small scikit-learn model, runnable in 5 minutes with no credentials.
- [ ] P3. Docs: README, one page per module, the example as a notebook.
- [ ] P4. Release 0.1 on PyPI (`pip install ordershift`) together with the preprint, and cite it in the paper.
