---
title: "Patient or hospital? Lab-ordering habits move an ICU foundation model's predictions"
author: "Ali Ahmadi (Berliner Hochschule für Technik)"
status: "DRAFT skeleton. Introduction, related work and methods are drafted. Results and discussion wait for the full data."
reporting: "TRIPOD+AI (Collins et al., 2024); checklist in paper/tripod_ai_checklist.md (to do)"
bibliography: references.bib
---

<!--
How to read this draft (for Ali):
- [@key] is a citation; the keys are in references.bib.
- TODO(data) marks numbers that only the full-data run can fill.
- Every claim in Results must come from a file under results/ produced by a script in this repo.
  Write the sentence next to the file it comes from, so a reviewer can check it.
-->

# Abstract

**Background.** ICU foundation models are trained on records that show not only how sick a patient is, but also how their hospital works: which lab tests it orders, and how often. If a model learns those habits, it will behave differently at a hospital with different habits, even for the same patient.

**Methods.** We pretrained the DeepEHR architecture [@yang2026deepehr] on one hospital (MIMIC-IV) and studied it at TODO(data) unseen eICU hospitals and one Chinese hospital (Zigong). We measured each hospital's lab-ordering profile, then replayed MIMIC-IV patients as if each eICU hospital had ordered their tests, keeping each patient's own values. We compared risk changes against a matched control with the same number of tests, related real per-hospital performance to ordering distance, and asked which alarm threshold keeps a fixed nurse alarm budget. Hypotheses, metrics and tests were pre-registered (`docs/analysis_plan.md`).

**Results.** TODO(data)

**Conclusions.** TODO(data)

# 1. Introduction

A lab result in an electronic health record carries two kinds of information. The value says something about the patient. The fact that the test was ordered at all, and when, says something about the clinician's worry and about the hospital's routines. Agniel et al. showed that the timing of a lab test predicted survival better than its result for most of the tests they studied [@agniel2018biases]. Models that learn from records therefore learn partly from clinicians' decisions [@beaulieujones2021shoulders].

That is not a problem in itself. Clinicians' worry is informative. It becomes a problem when the model moves to a hospital whose routines differ. A model that has learned "lactate ordered three times in 12 hours means danger" will raise alarms at a hospital that checks lactate on every patient, and miss patients at a hospital that rarely does. Mortality models built on the multi-centre eICU database lose accuracy from one hospital to another [@singh2022generalizability; @zhang2021empirical], and a widely deployed sepsis model performed far worse in external validation than reported [@wong2021epic]. Dataset shift of this kind is a known clinical risk [@finlayson2021clinician], but its cause is rarely pinned down.

Foundation models for EHRs make the question more urgent. They are pretrained once on large, often single-system data, then reused across tasks and hospitals [@wornow2023shaky]. If what they absorb in pretraining includes local ordering habits, every downstream task inherits that dependence. DeepEHR, a recent ICU foundation model pretrained to forecast the next events of a stay, reaches strong results across eight databases [@yang2026deepehr]. Its forecasting objective treats *which* events occur, and when, as something to model. That makes it a natural place to ask whether the representation encodes the patient or the hospital.

We make three contributions:

1. **Ordering profiles.** Across TODO(data) eICU hospitals, we measure how often each hospital orders 15 common lab tests in the first 48 hours, and show that hospitals disagree most on the discretionary tests that also carry the strongest outcome signal.
2. **A controlled stress test.** We replay the same MIMIC-IV patients under other hospitals' ordering habits and compare the risk changes with a matched control that changes only the number of tests. This separates "the model reacts to habits" from "the model reacts to more data".
3. **Alarm budgets.** We translate risk changes into what a ward sees: alarms per patient. We show how a threshold set at the development hospital behaves elsewhere, and compare a worst-case threshold with a label-free local one.

# 2. Related work

**Healthcare process in EHR data.** Lab orders, their timing and their absence reflect clinical judgement and local practice [@agniel2018biases]. Risk models can succeed partly by reading this judgement [@beaulieujones2021shoulders]. We measure the process directly, per hospital, and test whether a foundation model depends on it.

**Hospital-to-hospital generalisation in the ICU.** In eICU, mortality models trained on some hospitals lose performance on others, and domain-generalisation methods rarely beat plain training [@zhang2021empirical; @singh2022generalizability]. These studies report *that* performance drops. We ask whether one mechanism, ordering habits, explains *where* it drops.

**Shortcut learning.** Deep models often rely on cues that predict the label in the training data but are not the intended signal, such as hospital-specific markers on chest radiographs [@zech2018variable; @degrave2021shortcuts; @geirhos2020shortcut]. Ordering habits are a candidate shortcut for EHR models, harder to see because they are part of the data rather than an artefact on top of it.

**EHR foundation models.** Pretrained EHR models promise reuse across tasks and sites, but their evaluation rarely tests robustness to site practice [@wornow2023shaky]. We pretrain DeepEHR's architecture on a single hospital so that every evaluation hospital is truly unseen [@yang2026deepehr].

**Alarm burden.** Too many alarms lead staff to ignore them [@sendelbach2013alarm]. Thresholds are usually set to a target sensitivity on development data. We set them to an alarm budget instead and study how that budget holds up at other hospitals.

# 3. Methods

The analysis plan, including hypotheses H1 to H5, was committed before any full-data result existed (`docs/analysis_plan.md`; changes in `docs/deviations.md`). Reporting follows TRIPOD+AI [@collins2024tripodai].

## 3.1 Data

| Role | Source | Stays | Notes |
|---|---|---|---|
| Development | MIMIC-IV v3.1 [@johnson2023mimiciv] | TODO(data) | Beth Israel Deaconess Medical Center, Boston |
| Unseen hospitals | eICU-CRD v2.0 [@pollard2018eicu] | TODO(data) | hospitals with ≥ 100 stays |
| Unseen country | Zigong ICU infection v1.0 [@xu2022zigong] | TODO(data) | Zigong Fourth People's Hospital, China |

All three are credentialed PhysioNet datasets [@goldberger2000physionet], used under their data use agreements. Patient-level data stayed on the author's machine. Only aggregate tables left it.

Stays were harmonised with HarmoICU (DeepEHR's pipeline, pinned commit `1e2ae16`) without changes to its cohort or label definitions. The input is the first 48 hours of each ICU stay, and the outcome is in-hospital mortality.

## 3.2 Model

We pretrained DeepEHR's architecture and its continuous-time event-forecasting objective [@yang2026deepehr] on the MIMIC-IV training split. Event types were mapped to DeepEHR's released 226-type vocabulary. Normalisation statistics were fitted on the training split only. TODO(data): epochs, GPU hours, final validation loss.

A logistic regression on frozen, standardised 768-dimensional embeddings predicts in-hospital mortality (L2, C = 0.1). It is trained on MIMIC-IV only and never refitted.

**Baselines.** LightGBM on per-lab and per-vital summaries (count, minimum, maximum, last value), and a GRU trained from scratch on the same event sequences. TODO: implementation.

## 3.3 Ordering profiles

For each hospital *h* and lab *ℓ*, the ordering rate *r(h, ℓ)* is the number of results in the first 48 hours per patient-day, averaged over stays. 15 labs were fixed in advance and grouped into *discretionary* (lactate, pH, paO2, troponin, bilirubin, INR) and *routine* (creatinine, potassium, sodium, glucose, WBC, platelets, haemoglobin, magnesium). The spread of a lab across hospitals is log((P90 + 0.01) / (P10 + 0.01)). The ordering distance between two hospitals is the mean absolute difference of log rates over the 15 labs (`poh.profiles.profile_distance`).

## 3.4 Stress test

For each eICU hospital *h*, each MIMIC-IV test stay is replayed as if *h* had ordered its labs (`poh.stress.shift_events`). For lab *ℓ*, let ρ = *r(h, ℓ)* / *r*(MIMIC-IV, ℓ), clipped to [0.01, 10].

The confirmatory replay removes results only. If ρ < 1, each recorded result is kept with probability ρ; if ρ ≥ 1, the lab is left as recorded. Only real results are deleted, so no physiology is invented. An exploratory replay also adds results when ρ > 1 (Poisson rate (ρ − 1) times the stay's own rate, values interpolated from the patient's own results); it cannot add a lab the stay never had.

The **matched control** uses one common ratio for all labs, chosen so the expected total number of lab results equals the hospital scenario's. A difference between scenario and control is therefore due to *which* tests change, not *how many*. For H2b, each hospital is also replayed with its ratios applied to the discretionary labs only and to the routine labs only, each with its own matched control spread over all labs. Routine labs, ordered for nearly every patient, carry little of the clinician's worry and serve as a negative control [@shahin2026darkmatter]. INR has no event in DeepEHR's vocabulary and is left out of the replay.

Every scenario is replayed with five random seeds, re-encoded with the frozen encoder and scored with the frozen head. The primary metric is the mean absolute change in the logit of predicted risk, averaged over seeds per stay and then over stays; the logit scale keeps stays near 0 or 1 from hiding change. We also report mean Δ risk, AUROC, and the share of stays above the baseline alarm threshold.

## 3.5 Real transfer

Per eICU hospital with ≥ 100 stays and ≥ 10 deaths, we compute AUROC (1,000 bootstrap resamples) and calibration-in-the-large. Zigong is reported the same way. The association between AUROC and ordering distance is estimated by inverse-variance-weighted meta-regression, adjusted for mean APACHE IV predicted mortality, median age, bed count and teaching status.

## 3.6 Alarm thresholds under a budget

The budget is the share of stays flagged at MIMIC-IV (10%). Three policies are compared at each hospital:

- the **home threshold**, set on MIMIC-IV;
- the **robust threshold**, the largest threshold that meets the budget in any stress scenario;
- the **local, label-free threshold**, set from the hospital's own score distribution without outcomes.

Because the number of alarms can only fall as the threshold rises, each threshold is found by bisection, with no outcome labels (`poh.alarms`).

## 3.7 Statistics

The tests are those in the analysis plan, implemented in `poh.hypotheses` before the data was analysed. H1 and H2 are primary (α = 0.05). H3 to H5 and the baseline comparison are Holm-corrected together. Everything else is exploratory and reported with confidence intervals only.

# 4. Results

<!-- One subsection per figure. Write each sentence from the CSV next to the figure. -->

## 4.1 Hospitals disagree most on discretionary tests (H1)
TODO(data). Figure 1: `results/eicu/fig1_ordering_heatmap.png`. Table: `results/eicu/variation_across_hospitals.csv`.

## 4.2 The model reacts to ordering habits, not just test counts (H2, H3)
TODO(data). Figure 2: `results/paper/fig2_stress_profile_vs_control.png`. Figure 3: `results/paper/fig3_dose_response.png`.

## 4.3 Real performance and ordering distance (H4)
TODO(data). Figure 4: `results/paper/fig4_real_transfer.png`.

## 4.4 Alarm budgets (H5)
TODO(data). Figure 5: `results/paper/fig5_alarm_policies.png`.

## 4.5 Baselines
TODO(data).

# 5. Discussion

TODO(data). Planned points:

- What the size of the effect means at the bedside, in alarms per nurse shift.
- Whether ordering dependence is a flaw or useful information, and when to remove it.
- Limitations: one development hospital; our own pretraining instead of the official 8-database weights; synthetic replay cannot capture why a clinician orders a test; eICU data are from 2014–2015.

# 6. Data and code availability

Code: github.com/1371aliahmadi/patient-or-hospital (MIT). DeepEHR is used under CC BY-NC 4.0. MIMIC-IV, eICU-CRD and the Zigong database are available to credentialed users from PhysioNet. Only aggregate results are in the repository.
