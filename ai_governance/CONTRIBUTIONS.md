# CONTRIBUTIONS

The pipeline is split into distinct modules with exactly one owner each. The owner wrote or
reviewed every line of the module, ran its tests, and can justify each choice made in it.
We are 5 students, so the pipeline has 5 modules (one per student) instead of 4.

The module names match the `Module` column of [PROMPT_LOG.md](PROMPT_LOG.md), and every
student has at least one entry in PROMPT_LOG.md and in [AI_AUDIT.md](AI_AUDIT.md).

## Ownership matrix

| #   | Module                      | Owner                      | Files                                                                                                                                                      | PROMPT_LOG | AI_AUDIT |
| --- | --------------------------- | -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- | -------- |
| 1   | Data: cleaning and splits   | Eloi Lacour                | `src/phishing/config.py`, `src/phishing/data.py`, `scripts/make_splits.py`, `scripts/eda.py`, `notebooks/v1.ipynb`, `data/README.md`, `tests/test_data.py` | 1          | 1        |
| 2   | Features: URL and PhishTank | Camille Leyris             | `src/phishing/features.py`, `src/phishing/phishtank.py`, `scripts/check_features.py`, `scripts/fetch_phishtank.py`, `tests/test_features.py`               | 4          | 4        |
| 3   | Modeling and experiments    | Eliott Roussille           | `src/phishing/url_text.py`, `experiments/`, `notebooks/week3.ipynb`, `notebooks/v2_best_model.ipynb`, `tests/test_url_text.py`                             | 2, 3       | 2, 3     |
| 4   | Evaluation, baseline, risk  | Alexandra de Parcevaux     | `src/phishing/evaluation.py`, `src/phishing/risk.py`, `notebooks/week2.ipynb`, `tests/test_evaluation.py`, `tests/test_risk.py`                            | 5          | 5        |
| 5   | Error analysis and report   | Charlotte Huon de Kermadec | `report/Report_Group_XX.pdf`, error analysis sections of `notebooks/week3.ipynb` and `notebooks/v2_best_model.ipynb`, `README.md`                          | 6          | 6        |

## Interfaces between modules

| From → To | Contract                                                                                                      |
| --------- | ------------------------------------------------------------------------------------------------------------- |
| 1 → 2, 3  | `data/processed/{train,val,test}.csv`, labels 0/1, no missing value, `url` column never used as a raw feature |
| 2 → 3     | `features.url_features(url)` and the list of portable features (match rate ≥ 99 % in `check_features.py`)     |
| 3 → 4     | `predict_proba` output in [0, 1] for the validation split (test split read once, in week 4)                   |
| 4 → 5     | `classification_metrics`, `risk_level_table`, confusion matrix and calibration figures in `outputs/`          |

## Shared work

- `ai_governance/PROMPT_LOG.md` and `ai_governance/AI_AUDIT.md`: one entry or more per student,
  written by the owner of the module concerned.
- Final test evaluation: run once, from `notebooks/v2_best_model.ipynb`.
