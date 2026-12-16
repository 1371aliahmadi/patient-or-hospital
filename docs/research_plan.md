# Research plan

**Question.** Do ICU foundation models learn the patient's physiology or the hospital's test-ordering habits, and do those habits decide where the model fails?

**Model.** DeepEHR's architecture and pretraining objective, pretrained by us on MIMIC-IV only (one hospital), so that every eICU hospital and Zigong are unseen. The official 8-database weights are a later comparison if access is granted.

**Hypotheses, metrics and tests are fixed in [analysis_plan.md](analysis_plan.md).**

**Work packages**

1. Ordering profiles: how differently eICU hospitals order lab tests (frequency, coverage, clock time). `scripts/explore_eicu_ordering.py`
2. DeepEHR pretraining on MIMIC-IV; mortality head on frozen embeddings. `scripts/deepehr/pipeline.py`
3. Stress test: replay MIMIC-IV stays under eICU hospitals' ordering profiles, keeping physiology fixed, and measure how far predicted risk and alarms move. Baselines: LightGBM and a GRU trained from scratch.
4. Real transfer: per-hospital performance on eICU and on Zigong, against each hospital's ordering distance from MIMIC-IV (mixed-effects model).
5. Worst realistic ordering shift (constrained optimisation) and the alarm threshold that meets a nurse alarm budget under it.
6. Explanation check (planted timing shortcut; Integrated Gradients, SmoothGrad) and a fix (timing-invariance augmentation).
7. Preprint following TRIPOD+AI.
