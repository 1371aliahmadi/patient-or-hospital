# Pre-registered analysis plan

**Status:** frozen before any full-data result exists. The git commit that adds this file is its timestamp. **Amendment 1 (17 Dec 2026)**, also before any full-data result, changed H2 and H3, added H2b and extended the exploratory list. **Amendment 2 (18 Dec 2026)**, before any full-data result, added the training-diversity extension (section 6b) and the cross-country extension (section 6c); **Amendment 4 (20 Dec 2026)**, before any model result, added a second open foundation model (section 6d) and the reporting plan (section 8); none of the section 6c datasets beyond MIMIC-IV, eICU and Zigong had been downloaded. The reasons are in `docs/deviations.md`. Registered on OSF on 21 Dec 2026: https://osf.io/yuwbx (frozen version: git tag `prereg-2026-12-21`, commit 7ea53f3; implementation corrections of 20 Dec are in `docs/deviations.md`).
Results from the open eICU demo (46 hospitals, 861 stays) were seen before writing it and helped choose the hypotheses. They are not part of the confirmatory analysis.

**Why pre-register?** With many hospitals, labs and metrics, there is always *some* split that looks significant. Writing down the hypotheses, metrics, tests and thresholds now, before the real data is in, means a "yes" later is believable. Anything we decide after seeing results is labelled *exploratory*.

## 1. Research question

Does an ICU foundation model learn the patient's physiology, or the hospital's habits for ordering lab tests? And do those habits predict where the model fails?

## 2. Data and model

| Role | Data | Use |
|---|---|---|
| Development (one hospital) | MIMIC-IV v3.1 | Pretrain DeepEHR, train the mortality head, set thresholds |
| Unseen hospitals | eICU-CRD v2.0, hospitals with ≥ 100 stays | Ordering profiles, stress test, real transfer |
| Unseen country | Zigong ICU infection v1.0 (China) | Real transfer only |

- **Model.** DeepEHR architecture and pretraining objective (github.com/YXNTU/DeepEHR at commit `1e2ae16`), pretrained by us on the MIMIC-IV training split only. Settings are the `scripts/deepehr/pipeline.py` defaults (30 epochs, batch 32, AMP). If training must stop early, the last saved checkpoint is used and the epoch count is reported.
- **Cohort, input window and labels** follow HarmoICU at the pinned commit without changes. The input is the first 48 h of the ICU stay. The outcome is in-hospital mortality (`IN_HOSPITAL_MORTALITY`).
- **Mortality head.** Logistic regression (standardised embeddings, C = 0.1) on frozen MIMIC-IV TRAIN embeddings. It is never refitted on eICU or Zigong.
- **Labs studied** (fixed list, 15): lactate, creatinine, potassium, sodium, glucose, point-of-care glucose, WBC, platelets, haemoglobin, bilirubin, pH, paO2, troponin, INR, magnesium.
  - *Discretionary* (ordered when the clinician is worried): lactate, pH, paO2, troponin, bilirubin, INR.
  - *Routine* (daily panels): creatinine, potassium, sodium, glucose, WBC, platelets, haemoglobin, magnesium.
  - Point-of-care glucose is in neither group.

## 3. Hypotheses

Each hypothesis states the test and what counts as support. α = 0.05. Two-sided unless marked one-sided.

### H1. Hospitals disagree more on discretionary labs than on routine labs (primary, descriptive)
- **Metric.** For each lab, the ratio of the 90th to the 10th percentile, across hospitals, of tests per patient-day in the first 48 h.
- **Test.** Median log((P90 + 0.01)/(P10 + 0.01)) in the discretionary group minus the median in the routine group (0.01 tests per day keeps the ratio finite for labs some hospitals never order). Permutation test (10,000 relabellings of the groups), one-sided.
- **Support.** Difference > 0 and p < 0.05.

### H2. The model reacts to ordering habits beyond the number of tests (primary)
- **Design (removal only).** Each MIMIC-IV TEST stay is replayed under each eICU hospital's ordering profile (`poh.stress`), keeping that stay's own values. For each lab the ratio is min(ρ, 1): a lab the hospital orders less often than MIMIC-IV is thinned to its rate, and a lab it orders more often is left as recorded. Only real results are deleted, so no values are invented. A matched control has the same expected number of lab events, removed equally from every lab.
- **Replicates.** Each scenario is replayed with 5 random seeds, and per-stay results are averaged over seeds.
- **Metric.** Per hospital: mean |Δ logit(predicted risk)| under that hospital's profile (*profile*) and under its matched control (*control*). The logit scale stops stays with risk near 0 or 1 from hiding change.
- **Test.** Wilcoxon signed-rank on paired (profile, control) across hospitals, one-sided (profile > control).
- **Support.** p < 0.05 **and** median profile/control ratio ≥ 1.5. A ratio between 1 and 1.5 with p < 0.05 is reported as "small effect".

### H2b. Discretionary labs move the model more than routine labs (secondary)
- **Rationale.** A test ordered for nearly every patient carries little information about the clinician's worry (Shahin et al. 2026, arXiv:2611.11726). Routine labs are close to that, so they act as a built-in negative control.
- **Design.** For each hospital, two removal-only scenarios: its ratios applied to the discretionary labs only (*D*), and to the routine labs only (*R*). Each has its own matched control, which removes the same expected number of lab events equally from all 15 labs.
- **Metric.** Per hospital: r_D = |Δ logit| under D divided by its control, and r_R likewise for R.
- **Test.** Wilcoxon signed-rank on paired (r_D, r_R) across hospitals, one-sided (r_D > r_R).
- **Support.** p < 0.05 after Holm correction.

### H3. Larger ordering differences cause larger risk changes (secondary)
- **Metric.** Ordering distance of each hospital from MIMIC-IV (`poh.profiles.profile_distance`, mean absolute log-rate difference) against mean |Δ logit| under its removal-only profile (H2 design).
- **Test.** Spearman correlation, one-sided (ρ > 0).

### H4. Real performance drops more at hospitals that order differently (secondary)
- **Sample.** eICU hospitals with ≥ 100 stays and ≥ 10 deaths.
- **Metric.** Per-hospital AUROC (1,000 bootstrap resamples for its standard error) and calibration-in-the-large (observed minus mean predicted mortality).
- **Model.** Inverse-variance-weighted meta-regression (residual variance never allowed below the bootstrap variance) of AUROC on ordering distance, adjusted for hospital mean APACHE IV predicted mortality, median age, number of beds and teaching status.
- **Support.** Distance coefficient < 0 with p < 0.05.
- **Interpretation.** A link between real performance and ordering distance cannot by itself show that the model learned ordering habits rather than physiology, because hospitals also differ in their patients (Shahin et al. 2026). H4 is therefore reported as a test of a joint hypothesis: the result is "consistent with" or "inconsistent with" ordering-driven failure given the case-mix adjustment, never proof of it. The causal evidence comes from H2 and H2b, where the patients are held fixed.
- **Zigong** is reported as one extra point (AUROC with 95% CI, ordering distance). It is too small a sample to test on its own.

### H5. Alarm budgets break under ordering shift (secondary)
- **Setting.** Threshold set on MIMIC-IV TEST so that 10% of stays are flagged (the budget).
- **Metric.** Share of eICU hospitals where the flagged share exceeds the budget by more than 20% relative (above 12%). Also, for each hospital, the flagged share and sensitivity under three policies: the home threshold, the worst-case robust threshold (`poh.alarms.robust_threshold` over the stress scenarios), and the label-free local threshold (set from that hospital's own scores).
- **Support.** At least 25% of hospitals exceed the budget under the home threshold. Sensitivity under each policy is reported descriptively.

### Comparison with simpler models (secondary, two-sided)
LightGBM on summary features (count, min, max, last per lab and vital) and a GRU trained from scratch on MIMIC-IV go through H2 and H4 the same way. We report whether DeepEHR's profile/control ratio (H2) is higher or lower than each baseline's (paired Wilcoxon across hospitals), with no prediction about direction.

## 4. Code

The tests above are implemented, with unit tests on simulated data, in `src/poh/hypotheses.py` (`h1_discretionary_vs_routine`, `h2_profile_vs_control`, `h3_dose_response`, `h4_meta_regression`, `h5_budget_breaches`, `holm`). The confirmatory results are whatever these functions return on the full data.

## 5. Multiple testing

H1 and H2 are primary and each is tested at α = 0.05. H2b, H3, H4, H5 and the baseline comparisons are corrected together with Holm's method. Everything else is exploratory, reported with confidence intervals and no p-values.

## 6. Exploratory (not confirmatory)

- Which single lab drives most of the risk change (leave-one-lab-out replay).
- **Full replay with added tests.** Labs a hospital orders more often than MIMIC-IV are also densified (values interpolated from the stay's own results). Exploratory because a lab a stay never had cannot be added, and interpolated values are smoother than real ones.
- **Severity-banded replay.** Ratios estimated separately within three bands of baseline predicted risk (tertile cut-offs fixed on MIMIC-IV TEST, applied unchanged to eICU), so that a hospital that orders lactate mainly for its sickest patients is replayed that way.
- **Worst realistic ordering shift.** The mixture of included hospitals' log-rate profiles (a point in their convex hull) that maximises mean |Δ logit| under the removal-only replay, found by Bayesian optimisation with 60 evaluations. Compared with the worst single hospital, and used as one more scenario for the robust alarm threshold.
- Clock-time shifts (morning rounds) as a separate stress.
- Explanation check: plant a timing shortcut, test whether Integrated Gradients and SmoothGrad find it, then try timing-invariance augmentation as a fix.
- Hourly alarms with snooze (`poh.alarms.optimise_threshold_snooze`), once rolling-window scoring exists.
- Official DeepEHR weights (8 databases), if access is granted. They were trained on eICU, so they are compared on the stress test (H2 design) only, not on real transfer.

## 6b. Extension E1: does training on more hospitals reduce the dependence? (pre-specified, exploratory)

**Question.** If the encoder is pretrained on patients from more hospitals, does it react less to ordering habits?

**Hospital split.** eICU hospitals with ≥ 100 stays are split at random (seed 2026), stratified by region and teaching status, into a *training pool* (half) and *held-out* hospitals (half). The split is drawn and committed before any eICU outcome is looked at. Held-out hospitals never enter any E1 training set.

**Training sets.** Every E1 model is pretrained on 20,000 stays, so size is fixed and only diversity changes:
- k = 0: 20,000 MIMIC-IV TRAIN stays.
- k = 5, 20, 50: 15,000 MIMIC-IV TRAIN stays plus 5,000 eICU stays drawn evenly from k pool hospitals. The sets are nested (the 5 hospitals are among the 20, the 20 among the 50). A hospital with fewer stays than its share gives all it has, and the shortfall is spread evenly over the others in the set.
- Each k is pretrained with 3 seeds (12 models). Same architecture and settings as the main model, except the stay count. The mortality head is fitted on the same 15,000 MIMIC-IV stays' embeddings for every model, so the head never sees eICU outcomes.

**Evaluation, on held-out hospitals only.** For each model: the H2 removal-only stress test (median profile/control ratio of mean |Δ logit| across held-out hospitals) and real transfer (median per-hospital AUROC).

**Analysis.** Trend across k with a mixed model (k as an ordinal fixed effect, pretraining seed as a random effect), reported with 95% confidence intervals and no p-value. The pre-specified expectation is that the profile/control ratio falls as k rises. Because E1 is exploratory, a flat or rising curve is reported as found.

**Cost note.** If 12 pretrainings exceed the available GPU time, seeds are cut before k values, and the cut is logged in `docs/deviations.md` before E1 results are seen.

## 6c. Extension E2: training and testing across countries (pre-specified, exploratory)

**Question.** Does a model trained in some countries depend more on ordering habits in a country it has never seen, and is diversity across countries worth more than diversity within one country?

**Datasets.** USA: MIMIC-IV, eICU (pool and held-out hospitals from section 6b), NWICU. Europe: HiRID (Bern), SICdb (Salzburg). Asia, *test only*: INSPIRE (Seoul, surgical patients), Zigong (infection patients). Not used: MIMIC-III (same hospital as MIMIC-IV) and EHRSHOT (not an ICU cohort). Asian sites are never trained on because their populations are narrow and small; they are always an unseen country.

**Outcome.** ICU mortality from the first 48 h, for every E2 model and site (HiRID has no in-hospital mortality).

**Harmonisation, fixed before any E2 outcome is looked at.**
1. *Mapping extension.* Observation types, including the plan's labs, that HarmoICU leaves unmapped for NWICU, HiRID, SICdb or INSPIRE are added from each database's own variable dictionary; Zigong gets its own reader. Every added mapping is listed in `docs/mapping_extensions.md` with source IDs, unit conversion and a check that its median and 5th/95th percentiles are clinically plausible next to MIMIC-IV's.
2. *Common vocabulary.* E2 models use only event types recorded in at least 1% of stays in every E2 database after step 1. The coverage table is reported. The E2 lab set is the plan's labs that are in the common vocabulary.
3. *Exclusion rule.* A database that after step 1 still supplies fewer than 10 of the 14 replayable plan labs leaves E2.
4. *Structural vs habitual missingness.* One training mix (A3) is also pretrained on each database's full vocabulary (A3-full), so a database never recording a test can be compared with hospitals ordering it differently.

**Training mixes.** 20,000 stays each, 3 pretraining seeds, same settings as section 6b; the ICU-mortality head is fitted on the mix's own TRAIN embeddings. If a database has too few stays, the shortfall is filled evenly from the other databases of the same region.
- A1, USA: 10,000 MIMIC-IV + 5,000 eICU pool + 5,000 NWICU.
- A2, Europe: 10,000 HiRID + 10,000 SICdb.
- A3, USA + Europe: 5,000 MIMIC-IV + 2,500 eICU pool + 2,500 NWICU + 5,000 HiRID + 5,000 SICdb.
- A3-full: A3 with full vocabularies.
That is 4 mixes x 3 seeds = 12 pretrainings.

**Test sites.** eICU held-out hospitals; the TEST splits of MIMIC-IV, NWICU, HiRID and SICdb when they are not in the model's training mix; INSPIRE; Zigong.

**Metrics.** (i) Stress test: TEST stays of the model's own training databases replayed (removal-only, 5 seeds) under each test site's ordering profile, with a matched control, giving a profile/control ratio of mean |Δ logit| per test site. (ii) Real transfer: AUROC and calibration-in-the-large per test site.

**Questions, all exploratory, reported with 95% confidence intervals and no p-values.**
- Q1. Do ordering profiles differ more between countries' sites than between eICU hospitals? (Descriptive, no model.)
- Q2. At the same size, does A3 (USA + Europe) depend less on ordering habits and transfer better than A1 (USA only) on Asian sites and eICU held-out hospitals?
- Q3. Is transfer symmetric: A1 tested on Europe vs A2 tested on the USA?
- Q4. How much worse are A3-full than A3 on unseen sites (structural vs habitual missingness)?
- Q5. Can a linear probe on A3 embeddings tell which database a stay came from? Reported with the caveat that decodable is not the same as used; the stress test stays the main evidence.

**Interpretation.** Outside the USA each region is one or two hospitals, and the sites differ in population and years (for example NWICU covers 2020-2022 and is COVID-rich). Results are about those sites, not about "European" or "Asian" practice. Real-transfer differences are reported as consistent or inconsistent with ordering-driven failure; the stress test, which keeps patients fixed, carries the causal claim.

**Cost note.** As in section 6b: if pretrainings exceed the available GPU time, seeds are cut before mixes, logged before results are seen.

## 6d. Extension E3: a second open foundation model on an hourly grid (pre-specified, exploratory)

**Question.** Does a foundation model that sees ICU data as an hourly grid depend on ordering habits as much as one that reads raw, time-stamped events (DeepEHR)?

**Model.** BAT (Bi-Axial Transformer; Jagd, DeVries and Winther, 2025), MIT licence, code at github.com/Katja-Jagd/YAIB. We use the released checkpoint pretrained on MIMIC-III + MIMIC-IV, the only released one that never saw eICU, so eICU hospitals are unseen for it as for our DeepEHR. The repository commit and the Hugging Face revision are pinned when downloaded. No other checkpoint is used.

**Input.** The YAIB cohort built with ricu (hourly grid), with YAIB's own preprocessing.

**Mortality head.** As in section 2: logistic regression (standardised embeddings, C = 0.1) on frozen embeddings of the first 48 h, fitted on MIMIC-IV TRAIN only, in-hospital mortality. If the YAIB cohort cannot give in-hospital mortality, ICU mortality is used and the change is stated.

**Replay.** Removal-only, as in H2, applied to the hourly grid before YAIB's imputation: for each lab, each observed hourly cell is kept with probability min(ρ, 1), where ρ is the hospital's ordering-rate ratio from section 3. Matched control and 5 seeds as in H2. The labs are the plan's labs that exist in YAIB's variable set. Removing hourly cells approximates removing results, because these labs are rarely measured more than once an hour; the share of cells holding more than one result is reported.

**Evaluation.** The H2, H2b and H3 designs on MIMIC-IV TEST stays, and real transfer (H4 design) on eICU hospitals. BAT's pretraining may have included these MIMIC-IV stays; the stress test measures the model's sensitivity, which this does not affect.

**Comparison.** Per hospital, BAT's profile/control ratio against DeepEHR's (paired; median difference with 95% bootstrap CI, no p-value). Because BAT and our DeepEHR differ in both architecture and pretraining data, a difference is reported as a difference between the two released models, not as an effect of the grid alone.

## 7. Rules we follow

1. The model, mortality head and thresholds are fixed on MIMIC-IV before any eICU or Zigong outcome is looked at.
2. eICU outcomes are opened only after the stress test (H2, H3) has run.
3. Hospitals are never dropped after seeing their results. The inclusion rules above are the only filter.
4. Every change to this plan is logged in `docs/deviations.md` with a date and a reason, and the paper reports it.
5. Only aggregate numbers leave the data machine (PhysioNet credentialed-data rules; see `docs/data_governance.md`).

## 8. How results are reported

The paper reports all analyses as one study, organised by question rather than by extension:

1. Do hospitals (and countries) order tests differently? (H1, E2-Q1)
2. Do ICU foundation models read those habits? (H2, H2b, H3; both models from E3)
3. What reduces the dependence: more hospitals, hospitals from other countries, or a different way of encoding the data? (E1, E2, E3)
4. What does it cost in practice: accuracy at new hospitals and alarm budgets? (H4, H5, E2 transfer)

The labels H1-H5 and E1-E3 are internal. In every table and figure, each result is marked as confirmatory (H1-H5, tested as in sections 3 and 5) or exploratory (sections 6 to 6d, estimates with confidence intervals and no p-values), and the paper links to this plan and to `docs/deviations.md`.
