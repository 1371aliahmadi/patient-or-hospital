# Patient or Hospital?

[![ci](https://github.com/1371aliahmadi/patient-or-hospital/actions/workflows/ci.yml/badge.svg)](https://github.com/1371aliahmadi/patient-or-hospital/actions/workflows/ci.yml)

**Do ICU foundation models learn the patient's physiology, or the hospital's lab-ordering habits?**

[Overview](#overview) · [Findings](#findings) · [Study design](#study-design) · [Reproducing](#reproducing) · [Repository structure](#repository-structure)

Preprint: [link to add] · Registration: [osf.io/yuwbx](https://osf.io/yuwbx)

## Overview

Hospitals differ in which lab tests they order and how often. Whether a test was ordered at all says something about how worried the clinician was, so a model can learn a hospital's ordering habits instead of the patient's body, and then fail where ordering differs.

We pretrained the DeepEHR ICU foundation model on MIMIC-IV only and tested it against the ordering habits of eICU hospitals in two ways:

- **Stress test.** MIMIC-IV test stays are replayed under the per-lab ordering rates of 20 eICU hospitals by removing results, never adding or changing values. A matched control removes the same expected number of results at random, so the effect of a hospital's *pattern* is separated from the effect of *less data*.
- **Real transfer.** Per-hospital discrimination in up to 130 unseen eICU hospitals, related to how differently each hospital orders.

A second open ICU foundation model (BAT) and two simpler models (LightGBM, GRU) went through the same stress test.

Hypotheses, metrics and tests were fixed in [docs/analysis_plan.md](docs/analysis_plan.md) and registered on OSF ([osf.io/yuwbx](https://osf.io/yuwbx), git tag `prereg-2026-12-21`). Every later change is dated in [docs/deviations.md](docs/deviations.md).

## Findings

| | Hypothesis | Result | Verdict |
|---|---|---|---|
| H1 | Hospitals disagree more on discretionary labs (lactate, blood gas, troponin, bilirubin) than on routine labs | spread 9.1x vs 1.8x across 202 hospitals, p = 0.004 | Supported |
| H2 | DeepEHR reacts to a hospital's pattern more than to random removal of the same amount | median pattern/control ratio 0.82; below 1 in 19 of 20 hospitals | Not supported |
| H2b | Discretionary labs move DeepEHR more than routine labs | ratio 0.73 | Not supported |
| H3 | The reaction grows with ordering distance from MIMIC-IV | Spearman rho 0.88, but the random-removal control rises even more (0.95): an effect of amount, not pattern | Supported |
| H4 | AUROC in eICU falls with ordering distance | slope -0.022 per unit, Holm p = 0.75 (111 hospitals) | Not supported |
| H5 | Alarm thresholds set on MIMIC-IV break the alarm budget in at least 25% of hospitals | 7% of 143 hospitals | Not supported |

- **Both foundation models track how much is missing, not whose habits it follows.** BAT gave the same picture (ratio 0.88). The GRU, which sees an explicit measurement mask, reacted to the pattern (ratio 1.14).
- **Why:** removing single labs shows that DeepEHR leans on routine labs (white cell count, platelets) that hospitals order at similar rates. Summing single-lab effects predicts each hospital's ratio (DeepEHR 0.87 predicted vs 0.82 observed). DeepEHR's embeddings do encode which labs were measured (probe R² 0.77-0.89); its predictions just depend little on it.
- **The eICU transfer gap is real but not caused by ordering differences:** DeepEHR's per-hospital AUROC was about 0.13 lower than in MIMIC-IV, unrelated to ordering distance or to missing treatment records.
- **Robust to:** patients seen in training (AUROC 0.917 on unseen patients), severity-dependent ordering (ratio 0.81), and a fixed data-quality rule for incomplete lab feeds.

![Figure 1](results/figures/fig1_ordering_spread.png)
![Figure 2](results/figures/fig2_stress_test.png)
![Figure 3](results/figures/fig3_transfer.png)

All numbers are in [results/confirmatory/mimic4/results_table.csv](results/confirmatory/mimic4/results_table.csv) and the folders under `results/`.

## Study design

| | Data |
|---|---|
| Pretraining | MIMIC-IV v3.1 (one academic centre, US), DeepEHR architecture and code, 30 epochs |
| Stress test | 9,143 labelled MIMIC-IV test stays; ordering profiles of the 20 largest eICU hospitals; 5 seeds per scenario |
| Real transfer | eICU-CRD v2.0, never seen in training |
| Second foundation model | BAT, released MIMIC-III + MIMIC-IV checkpoint (`Katja-Jagd/bat-pretrained-mimiciii-mimiciv-base`, revision 289bf47), YAIB Mortality24 cohorts built with ricu |
| Comparators | LightGBM on summary features, GRU on an hourly grid with a measurement mask |

**Why we pretrain DeepEHR ourselves.** DeepEHR's official weights are gated behind access to all eight of its training databases, and they include eICU. We pretrain the same architecture with the authors' code on MIMIC-IV only, so every eICU hospital is truly unseen. `scripts/deepehr/` fills two gaps in the released code: it maps single-database builds onto DeepEHR's 226-event vocabulary (`align_vocab.py`) and refits the input normalisation that was not released (`fit_robust_stats.py`, training split only).

## Reproducing

```
git clone --recurse-submodules https://github.com/1371aliahmadi/patient-or-hospital.git
cd patient-or-hospital
conda create -n poh python=3.10 -y
conda activate poh
pip install -e ".[dev]"
pytest
```

You need credentialed PhysioNet access to MIMIC-IV and eICU-CRD. Setup, data paths and downloads: [docs/setup.md](docs/setup.md), [docs/data_download.md](docs/data_download.md).

| Step | Command |
|---|---|
| Hospital ordering profiles (H1) | `python scripts/explore_eicu_ordering.py --dataset eicu` |
| DeepEHR pretraining on MIMIC-IV | `python scripts/deepehr/pipeline.py --name mimic4 --raw MIMIC4=mimic4 --epochs 30` |
| eICU through HarmoICU | `python scripts/deepehr/pipeline.py --name eicu --raw eICU=eicu` |
| Stress test (H2, H2b, H3) | `python scripts/stress/run_stress.py --mimic-run mimic4 --eicu-run eicu --n-hospitals 20` |
| Real transfer (H4, H5) | `python scripts/transfer/run_transfer.py --mimic-run mimic4 --eicu-run eicu` |
| Baselines | `python scripts/baselines/run_baseline.py --model lgbm --mimic-run mimic4 --eicu-run eicu` (and `--model gru`) |
| BAT | `python scripts/bat/run_bat.py --mimic-run mimic4 --eicu-run eicu --bat-dir <bat folder> --batch 128` (cohorts: `scripts/bat/`) |
| Per-lab removal | add `--extra per-lab` to the stress, baseline and BAT commands |
| Severity-banded replay | `Rscript scripts/limitations/ricu_sofa.R <sofa.csv>`, then `run_stress.py ... --extra severity --sofa <sofa.csv> --seeds 1` |
| Embedding probe | `python scripts/limitations/probe_embeddings.py --mimic-run mimic4 --bat-dir <bat folder>` |

[notebooks/paper_analyses.ipynb](notebooks/paper_analyses.ipynb) records the runs that assembled these outputs into the paper's tables, figures and limitation checks.

## Repository structure

| Folder | Contents |
|---|---|
| `src/poh/` | Data paths, loaders, ordering profiles, replay, hypothesis tests, BAT wrapper |
| `scripts/` | Runnable analyses and the DeepEHR, BAT and data pipelines |
| `notebooks/` | Record of the runs behind the paper's tables and figures |
| `tests/` | pytest |
| `results/` | Aggregate tables and figures only, never patient rows |
| `docs/` | Analysis plan, deviations log, setup, data download, data governance |
| `third_party/DeepEHR` | DeepEHR (git submodule, CC BY-NC 4.0) |

## Data

All datasets come from PhysioNet under their data use agreements and are never stored in this repository. Details: [docs/data_governance.md](docs/data_governance.md).

## Licence

Code: MIT. DeepEHR: CC BY-NC 4.0 (its authors). BAT model code in `src/poh/bat_model.py`: MIT, from YAIB.
