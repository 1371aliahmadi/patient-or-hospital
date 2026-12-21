# Patient or Hospital?

[![ci](https://github.com/1371aliahmadi/patient-or-hospital/actions/workflows/ci.yml/badge.svg)](https://github.com/1371aliahmadi/patient-or-hospital/actions/workflows/ci.yml)

**Do ICU foundation models learn the patient's physiology, or the hospital's lab-ordering habits?**

[Overview](#overview) · [Findings so far](#findings-so-far) · [Study design](#study-design) · [Quick start](#quick-start) · [Repository structure](#repository-structure)

## Overview

Hospitals differ in which lab tests they order, how often, and at what time of day. Whether a test was ordered at all says something about how worried the clinician was. A model can learn to read those habits instead of the patient's body, and then fail at a hospital that orders differently.

This project measures that for DeepEHR, an open ICU foundation model. We pretrain it on MIMIC-IV (one hospital), replay MIMIC-IV stays under the ordering habits of 200 eICU hospitals while keeping every recorded value unchanged, and test whether a hospital's habits predict where the model fails and where its alarm thresholds stop working.

Hypotheses, metrics and tests were fixed before any model result in [docs/analysis_plan.md](docs/analysis_plan.md), registered on OSF: [osf.io/yuwbx](https://osf.io/yuwbx). Every later change is dated in [docs/deviations.md](docs/deviations.md).

## Findings so far

### Hospitals disagree most on the tests that signal worry (H1)

Full eICU: 202 hospitals with at least 15 stays, 200,806 ICU stays, 18,002 deaths, first 48 h of each stay.

| | Spread across hospitals (90th / 10th percentile, tests per patient-day) | Tests per day, died vs survived |
|---|---|---|
| Lactate | 23× | 3.0× |
| Blood gas (pH, paO2) | 9× | 2.7× |
| Troponin | 67× | 1.5× |
| Routine labs (creatinine, potassium, sodium, glucose, WBC, platelets, haemoglobin) | 1.7–1.9× | 1.2–1.4× |

Spread is (P90 + 0.01) / (P10 + 0.01), as pre-registered, so labs that some hospitals never order stay finite.

- Discretionary labs spread about 5 times as much as routine labs (median 9.1× vs 1.8×; pre-registered permutation test, p = 0.003). H1 is supported.
- The labs hospitals disagree on most are also the ones whose ordering alone separates patients who die from those who survive.
- Timing differs too: the share of a hospital's lab results that arrive between 07:00 and noon ranges from 7% to 73%.

![ordering heatmap](results/eicu/fig1_ordering_heatmap.png)
![died vs survived](results/eicu/fig4_died_vs_survived.png)

Model results (H2 to H5) will be added here as they come in.

## Study design

| | Question | Data |
|---|---|---|
| H1 | Do hospitals disagree more on discretionary labs than on routine labs? | eICU |
| H2 | Does the model react to a hospital's ordering profile more than to removing the same number of tests at random? | MIMIC-IV stays replayed under eICU profiles |
| H2b | Do discretionary labs move the model more than routine labs? | same |
| H3 | Does the reaction grow with how different a hospital orders from MIMIC-IV? | same |
| H4 | On real data, do hospitals that order differently get worse predictions? | eICU, Zigong |
| H5 | Do alarm thresholds set on MIMIC-IV break the alarm budget at other hospitals? | eICU |

Further analyses (training on more hospitals, European and Asian ICU databases, a second open ICU foundation model) are specified in the analysis plan.

**Why we pretrain DeepEHR ourselves.** DeepEHR's official weights are gated behind access to all eight of its training databases. We pretrain the same architecture with the authors' code on MIMIC-IV only, so every eICU hospital and Zigong is truly unseen. `scripts/deepehr/` fills two gaps in the released code: it maps single-database builds onto DeepEHR's 226-event vocabulary (`align_vocab.py`) and refits the input normalisation that was not released (`fit_robust_stats.py`, training split only).

## Quick start

```
git clone --recurse-submodules https://github.com/1371aliahmadi/patient-or-hospital.git
cd patient-or-hospital
conda create -n poh python=3.10 -y
conda activate poh
pip install -e ".[dev]"
pytest
```

GPU setup, data paths and PhysioNet downloads: [docs/setup.md](docs/setup.md) and [docs/data_download.md](docs/data_download.md).

| Step | Command |
|---|---|
| Hospital ordering profiles (H1) | `python scripts/explore_eicu_ordering.py --dataset eicu` |
| DeepEHR pipeline test (demo, tiny) | `python scripts/deepehr/pipeline.py --name demo --raw MIMIC4=mimic4_demo --pilot` |
| DeepEHR pretraining on MIMIC-IV | `python scripts/deepehr/pipeline.py --name mimic4 --raw MIMIC4=mimic4 --epochs 30 --run-epochs 1` |
| eICU through HarmoICU | `python scripts/deepehr/pipeline.py --name eicu --raw eICU=eicu --steps stage1` |
| Ordering stress test (H2, H3) | `python scripts/stress/run_stress.py --mimic-run mimic4 --eicu-run eicu --n-hospitals 20` |
| Alarm budgets, synthetic demo | `python scripts/alarms_demo.py` |
| Figures and hypothesis tests | `python scripts/paper/make_figures.py` |

Pretraining resumes from its last checkpoint: rerun the same command to continue.

## Repository structure

| Folder | Contents |
|---|---|
| `src/poh/` | Data paths, eICU loader, ordering profiles, replay, hypothesis tests, alarm thresholds |
| `scripts/` | Runnable analyses, data download, DeepEHR pipeline |
| `tests/` | pytest |
| `results/` | Aggregate tables and figures only, never patient rows |
| `docs/` | Analysis plan, deviations, setup, data download, data governance |
| `third_party/DeepEHR` | DeepEHR (git submodule, CC BY-NC 4.0) |

## Data

All datasets come from PhysioNet under their data use agreements and are never stored in this repository. Patient-level data stays outside the project folder and is never sent to online services. Details: [docs/data_governance.md](docs/data_governance.md).

## Licence

Code: MIT. DeepEHR: CC BY-NC 4.0 (its authors).
