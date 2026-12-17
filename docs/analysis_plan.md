# Pre-registered analysis plan

**Status:** frozen before any full-data result exists. The git commit that adds this file is its timestamp. **Amendment 1 (17 Dec 2026)**, also before any full-data result, changed H2 and H3, added H2b and extended the exploratory list. The reasons are in `docs/deviations.md`. This version is registered on OSF (link added when registered).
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
- Official DeepEHR weights (8 databases), if access is granted.

## 7. Rules we follow

1. The model, mortality head and thresholds are fixed on MIMIC-IV before any eICU or Zigong outcome is looked at.
2. eICU outcomes are opened only after the stress test (H2, H3) has run.
3. Hospitals are never dropped after seeing their results. The inclusion rules above are the only filter.
4. Every change to this plan is logged in `docs/deviations.md` with a date and a reason, and the paper reports it.
5. Only aggregate numbers leave the data machine (PhysioNet credentialed-data rules; see `docs/data_governance.md`).
