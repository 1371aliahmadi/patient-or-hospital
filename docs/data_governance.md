# Data governance

| Dataset | Access | May an online service (incl. Claude) see patient rows? |
|---|---|---|
| eICU-CRD demo 2.0.1, MIMIC-IV demo 2.2 | Open (ODbL) | Yes |
| eICU-CRD 2.0, MIMIC-IV 3.1, Zigong 1.0 | Credentialed, DUA signed | **No** |

Rules this repository follows:

1. All data lives under `POH_DATA_ROOT` (default `C:\EHR-data`), outside the project folder. `poh.config.check_outside_project` refuses a data path inside the repo.
2. Intermediate files with patient rows (HarmoICU outputs, DeepEHR inputs, embeddings, checkpoints) live under `POH_WORK_ROOT`, also outside the repo.
3. Only aggregate outputs are committed to `results/`: per-hospital rates over at least `--min-stays` stays, model metrics and figures.
4. Credentialed data is never sent to online services or LLM APIs, following PhysioNet's guidance on [responsible use with online services](https://physionet.org/news/post/llm-responsible-use/). When asking an AI assistant for help, share code, error messages and aggregate results only.
5. DeepEHR is CC BY-NC 4.0: research use with attribution, no commercial use.
