# Phishing URL Detection and Risk Scoring

ESILV A4 Machine Learning project (2026-2027).

Team: Alexandra de Parcevaux, Camille Leyris, Charlotte Huon de Kermadec, Eliott Roussille, Eloi Lacour.

Goal: classify URLs as legitimate (0) or phishing (1) from lexical and domain
features, and give each URL a risk score from 1 to 10:

```plaintext
risk score = 1 + 9 * P(phishing)
low: [1, 4)    medium: [4, 7)    high: [7, 10]
```

## Repository structure

The layout follows the mandatory structure of the course (`Group_XX_DS_Project.zip`).

```plaintext
.
├── requirements.txt      # pinned versions
├── notebooks/
│   ├── v1.ipynb              # first look at the data
│   ├── week2.ipynb           # data preparation and baseline
│   ├── week3.ipynb           # model development and experiments
│   └── v2_best_model.ipynb   # best model: comparison, final test, PhishTank
├── src/phishing/
│   ├── config.py         # paths and constants
│   ├── data.py           # load, clean, feature groups, split
│   ├── features.py       # lexical features from a raw URL
│   ├── url_text.py       # extra URL features, char TF-IDF model, out-of-fold stacking
│   ├── phishtank.py      # PhishTank download and load
│   ├── risk.py           # risk score and risk level
│   └── evaluation.py     # metrics and figures
├── report/
│   └── Report_Group_XX.pdf
├── ai_governance/
│   ├── CONTRIBUTIONS.md  # ownership matrix (one module per student)
│   ├── PROMPT_LOG.md     # 6 high-stakes prompts
│   └── AI_AUDIT.md       # 6 flaws caught in AI outputs
├── data/
│   ├── raw/              # dataset_phishing.csv (Kaggle)
│   ├── external/         # phishtank_online_valid.csv (PhishTank)
│   ├── processed/        # splits and generated files
│   └── README.md         # how to get the data
├── scripts/
│   ├── make_splits.py      # clean + stratified 70/15/15 split
│   ├── eda.py              # first EDA on the train split
│   ├── check_features.py   # compare our URL features with the dataset
│   └── fetch_phishtank.py  # download PhishTank + compute URL features
├── experiments/          # model selection scripts and full experiment log
├── tests/
├── outputs/              # generated metrics and figures (not committed)
├── pyproject.toml
└── README.md
```

All paths are relative to the repository root (see `src/phishing/config.py`).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-deps
```

## Usage

```bash
# 1. put dataset_phishing.csv in data/raw/ (see data/README.md)
python scripts/make_splits.py
python scripts/eda.py
python scripts/check_features.py

# 2. best model (about 15 min on 4 cores; RUN_BENCHMARK = False skips the comparison)
jupyter nbconvert --to notebook --execute --inplace notebooks/v2_best_model.ipynb

# 3. optional, PhishTank test set
export PHISHTANK_USER_AGENT=phishtank/<your-username>
export PHISHTANK_APP_KEY=<key>
python scripts/fetch_phishtank.py
```

## Rules

- The test split is used only once, for the final evaluation.
- Scaling and feature selection are fitted inside a scikit-learn `Pipeline`,
  only on training folds.
- The `url` column is never given to a model as it is: only the transformers of
  `phishing.url_text` read it, inside the pipeline.
- All models are compared with the baseline using `phishing.evaluation`.

## Development

```bash
pytest
ruff check .
ruff format .
```

## Data sources

- Hannousse A., Yahiouche S. (2021). Towards benchmark datasets for machine learning
  based website phishing detection: An experimental study. Engineering Applications
  of Artificial Intelligence, 104, 104347.
- PhishTank: <https://phishtank.net>
