# Novelty check and design review: Patient or Hospital?

17 December 2026

## Verdict

The project is still novel. No paper found up to today replays real hospitals' lab-ordering profiles into an ICU foundation model, separates "which tests" from "how many tests" with a matched control, or asks what that does to an alarm budget. The field is moving fast toward this exact question, though: three groups circled it in the last six months, and one of them (the Celi group at MIT) published a theory paper in November that limits what the real-transfer part of the project can claim. The stress test (H2) is the strongest and least exposed contribution, and the plan should be reorganised around it.

## Closest work

The nearest empirical paper is a single-author study that splits ICU mortality features into physiological trajectories and observation patterns (counts, timing) and transfers them from MIMIC-III MetaVision to MIMIC-IV and 204 eICU hospitals ([Pike 2026](https://doi.org/10.48550/arXiv.2610.42126)). Trajectories transferred reliably, while observation-pattern features gave no clear benefit externally, beat trajectories in only about half of hospitals, and were hurt most by random thinning and by removing the last 12 hours. It uses gradient boosting and logistic regression on hand-made features, does no foundation model, no counterfactual replay of real hospital profiles, and does not relate per-hospital performance to how each hospital orders. It strongly supports your hypothesis and should be cited as the motivating result.

The second is a preprint showing that XGBoost trained only on which measurements were taken (no values) reaches AUROC 0.71 for mortality, 0.74 for sepsis and 0.81 for vasopressor use in MIMIC-IV ([Yu 2026](https://doi.org/10.20944/preprints202606.1130.v1)). It is single-hospital and names eICU validation as future work. Useful for your introduction: it gives a number for how much signal sits in ordering alone.

The third, and the one that changes the plan, is a theory paper arguing that representations learned from EHRs mix physiology with ordering intent, and that a cross-site invariance test cannot on its own tell whether a model learned biology or process ([Shahin 2026](https://doi.org/10.48550/arXiv.2611.11726)). Its worked example produces a 9.6-point cross-site gap with an unchanged biological mechanism, from case mix alone. It uses no patient data and names no foundation model. It recommends reporting cross-site results as tests of a stated joint hypothesis, and it points to interventional variation in ordering as the way to identify the mechanism. It does not consider simulated interventions such as your replay.

Older, theoretical or adjacent work fills in the rest. Missingness shift as a formal domain-adaptation problem was introduced with synthetic and semi-synthetic experiments ([Zhou 2023](https://doi.org/10.48550/arXiv.2211.02093) (not read in full)) and extended to missing-not-at-random data ([Stokes 2025](https://doi.org/10.48550/arXiv.2504.00322) (not read in full)); "clinical presence shift" for survival models on MIMIC-III was named earlier still ([Jeanselme 2022](https://doi.org/10.48550/arXiv.2205.13481) (not read in full)). ICareFM's authors note that how often a lab is measured signals suspected conditions and is hospital-specific, but they do not audit it ([Burger 2025](https://doi.org/10.1101/2025.07.25.25331635) (not read in full)). Vital-sign record density in eICU varies mostly between hospitals, not between units within a hospital ([Mikkelsen 2026](https://doi.org/10.2196/99638) (not read in full)), which supports treating ordering as a hospital-level trait. Charité's CLAIM group showed that deep ICU models lose up to 0.2 AUROC at new hospitals ([Rockenschaub 2023](https://doi.org/10.48550/arXiv.2303.15354) (not read in full)). A November preprint from ETH learns ICU representations from partial observations and mentions that ordering practice varies by hospital, but does not test reliance on it ([Krähenmann 2026](https://doi.org/10.48550/arXiv.2611.37749) (not read in full)). DeepEHR itself reports no site or shortcut analysis ([Yang 2026](https://doi.org/10.48550/arXiv.2612.09222)).

| Work | Model | Hospitals | Counterfactual ordering replay | Matched-count control | Per-hospital link to ordering | Alarm budget |
|---|---|---|---|---|---|---|
| Pike 2026 | GBM, LR | 204 eICU + MIMIC-IV | Random thinning and timing only | Yes, for timing | No | No |
| Yu 2026 | XGBoost | MIMIC-IV only | No | No | No | No |
| Shahin 2026 | Theory | None | No | No | No | No |
| Zhou 2023, Stokes 2025 | Theory, synthetic | None | No | No | No | No |
| **Patient or Hospital?** | **ICU foundation model + GBM + GRU** | **eICU + Zigong** | **Yes, real hospital profiles** | **Yes** | **Yes** | **Yes** |

## What changed since the 16 December check

Two findings are new. Shahin 2026 was missed and is now the most important paper to engage with. And the eICU-leakage concern from the last check no longer applies, because you pretrain on MIMIC-IV only, so every eICU hospital is truly unseen.

## Design improvements, most important first

**1. Make the stress test the core and reframe H4.** Shahin 2026 shows that a correlation between per-hospital AUROC and ordering distance cannot separate "the model learned habits" from "the hospitals have different patients". H2 is different: you hold each patient fixed and change only the ordering, so it measures the model's sensitivity, not biology. Write that contrast into the introduction, and report H4 as "consistent with / inconsistent with" a stated joint hypothesis, as they recommend. This turns their paper from a threat into your best citation.

**2. Fix the up-shift in the replay.** In the current design, extra results are added at (ρ − 1) times the stay's own rate. A MIMIC stay with no lactate therefore never gets one, however often the target hospital orders it. That is exactly the case that matters most: hospitals that check lactate on everyone. Interpolated values also invent smooth, out-of-distribution trajectories. Make thinning (ρ < 1) the confirmatory analysis, since deleting real results invents nothing, and move up-shifts to exploratory with this limitation stated. This needs an amendment to the analysis plan before any data is seen.

**3. Use routine labs as a built-in negative control.** Shahin 2026 shows that a test ordered for every patient removes the ordering gate. Your routine labs (creatinine, potassium, haemoglobin) are close to that. Replaying a profile that changes only routine labs should move risk very little; replaying one that changes only discretionary labs should move it a lot. This gives H2 a sharper, two-sided prediction.

**4. Add a severity-conditional shift.** A uniform ratio per lab ignores that hospitals that order more lactate mostly order it for sicker patients. A second scenario, with ratios estimated within APACHE IV severity bands per hospital, is closer to what a real hospital does and cheap to add.

**5. Make the optimisation part explicit.** "Worst realistic ordering shift" is in the research plan but not the analysis plan. Define it as the mixture of real hospital profiles (a point inside their convex hull) that maximises mean |Δ logit risk|, found by Bayesian optimisation over the mixture weights. It is your optimisation background doing real work and nobody has done it.

**6. Use Δ logit, not Δ probability.** |Δ risk| on the probability scale shrinks for patients near 0 or 1, so hospitals with healthier patients look more robust. Δ logit avoids this.

**7. Make the pre-registration real.** `analysis_plan.md` is not committed to git yet, and a git timestamp is easy to doubt. Commit it, then register it on OSF (free, takes 20 minutes) before the full eICU run.

## Repo state to check

The plan and manuscript name `src/poh/hypotheses.py`, `poh.stress`, `poh.alarms` and `references.bib`, but none of these is in the local folder, and `analysis_plan.md` and `manuscript.md` sit in the repo root, untracked. Run `git pull`. If the files still don't appear, they were never pushed and need writing.

Coverage: Papers marked "(not read in full)" were read from abstracts or search summaries only; the three that the verdict rests on (Pike, Yu, Shahin) came to me as automatic summaries of their full text, so check exact numbers against the papers before reusing them. A TechRxiv preprint (CLIO, Fu et al. 2025) that claims masked-prediction EHR models mix physiology with institutional policy could not be opened and its DOI did not resolve, so it is left out; look at it before submitting.
