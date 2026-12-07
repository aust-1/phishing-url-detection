# PROMPT_LOG

LLM used: Claude Code. We list the 6 prompts that had the most impact on the project.
For each one we give the context, the prompt as sent, the constraints we added, and what we kept.

| #   | Owner                      | Module     | Topic                                  |
| --- | -------------------------- | ---------- | -------------------------------------- |
| 1   | Eloi Lacour                | Data       | Cleaning and train / val / test split  |
| 2   | Eliott Roussille           | Modeling   | Experiment harness and domain leakage  |
| 3   | Eliott Roussille           | Modeling   | Out-of-fold TF-IDF stacking feature    |
| 4   | Camille Leyris             | Features   | Recomputing URL features for PhishTank |
| 5   | Alexandra de Parcevaux     | Evaluation | Risk score 1 to 10 and metrics         |
| 6   | Charlotte Huon de Kermadec | Report     | Error analysis of the final model      |

## 1. Cleaning and split (Eloi Lacour, week 2)

Context: first contact with `dataset_phishing.csv` (11,430 rows, 87 features, `url` and `status` columns).
We wanted a clean function and a split that we would not have to change later.

Prompt:

```text
I have a CSV with 89 columns: url (string), status ("legitimate" or "phishing"),
and 87 numeric features in this order: 56 URL features starting at length_url,
24 content features starting at nb_hyperlinks, 7 external features starting at
whois_registered_domain.

Write a Python function clean(df) -> DataFrame and split(df) -> dict of 3 DataFrames.

Constraints:
- map status to 0/1, raise an error if there is an unknown label
- if the same url appears with 2 different labels, drop all its rows
- then drop duplicated urls, keep the first one
- do not impute anything: raise an error if there is a missing value
- split 70/15/15, stratified on status, random_state=0
- the url column must never be returned as a feature
- no scaling or feature selection here, it will be done later inside a Pipeline
  fitted on training folds only

Do not guess the column groups by name, find them from the first column of each group
and check the sizes (56, 24, 7).
```

What we kept: the structure of `clean`, `split` and `feature_groups` in `src/phishing/data.py`.
What we changed: the first answer called `fillna(0)` "for safety" even though we asked for an error.
We removed it and added the `isna` check. We also added the `xy()` helper that refuses the `url` column.

## 2. Experiment harness and domain leakage (Eliott Roussille, week 3)

Context: the 14 baseline models were all above 93 % in random CV. We suspected that the same
domain (for example `google.com`) was in train and in validation.

Prompt:

```text
Context: binary classification of URLs, train split only (about 8,000 rows).
The test split must not be read by this code, do not load it.

I want an experiment harness exp.py with one function run(name, pipeline, features)
that:
1. runs 5-fold StratifiedKFold CV on train (accuracy, ROC AUC, Brier)
2. runs 5-fold StratifiedGroupKFold CV on train, groups = registered domain of the url
   (use tldextract offline, no network call)
3. fits on all train and scores on the validation split
4. appends one line to out/results.csv

Assumptions you must respect:
- every preprocessing step is inside the sklearn Pipeline, so it is refitted per fold
- same random_state=0 for all models, so folds are identical and comparisons are paired
- do not print the test score, there is no test score

Then tell me how to read the gap between random CV and domain CV.
```

What we kept: `experiments/exp.py`, and the idea to always report both CV scores.
What we checked: the first version computed the domain with `url.split("/")[2]`, so
`www.paypal.com` and `paypal.com` were 2 different groups. We replaced it with
`registered_domain()` based on the public suffix list. The gap was then 0.8 to 1.7 points.

## 3. Out-of-fold TF-IDF stacking feature (Eliott Roussille, week 3)

Context: a char TF-IDF + logistic regression on the raw URL got 93-94 %. We wanted to give its
probability to LightGBM as one extra feature without leaking the labels.

Prompt:

```text
I want a sklearn transformer OutOfFoldProba(estimator, n_splits=5, by_domain=True).

Input: DataFrame X that contains a "url" column. Output: one column "oof_proba".

Rules:
- fit_transform on training data must return out-of-fold probabilities: each row is
  scored by a model that never saw it (cross_val_predict, method="predict_proba")
- if by_domain=True, the inner folds are StratifiedGroupKFold grouped by registered
  domain, so no inner fold shares a domain
- after that, refit the estimator on all rows; transform() on new data uses this
  refitted model
- it must work inside a Pipeline / ColumnTransformer and inside an outer CV,
  so it must not keep any state between fits (use clone)

Give me also a unit test that shows the training output is not equal to the
in-sample predict_proba.
```

What we kept: the class in `src/phishing/url_text.py` and `tests/test_url_text.py`.
What we changed: the first answer overrode only `transform`, so sklearn called `fit` then
`transform` and the training rows got in-sample probabilities (near 0 or 1). We asked again
and overrode `fit_transform`. Gain measured: +0.55 point in random CV, +0.84 in domain CV.

## 4. Recomputing URL features for PhishTank (Camille Leyris, week 3)

Context: PhishTank gives only URLs. To test on it we must recompute the features ourselves,
and only the ones that match the dataset.

Prompt:

```text
The dataset has 56 URL features (length_url, nb_dots, nb_hyphens, ip, https_token, ...).
I don't have the code used to compute them.

Write url_features(url) -> dict for the features you can compute from the string only,
without any network call (no WHOIS, no DNS, no HTTP request).

Then write a script that compares our values with the dataset values on all rows and
gives a match rate per feature. A feature is "portable" only if it matches on at least
99 % of the rows. Don't assume a definition is correct, the script decides.
```

What we kept: `src/phishing/features.py` and `scripts/check_features.py`.
What we checked: the LLM was sure about several definitions (for example `https_token`)
that matched on less than 60 % of the rows. Only 26 features passed the 99 % rule. We
kept only those for the PhishTank model.

## 5. Risk score and evaluation (Alexandra de Parcevaux, week 2)

Context: the project asks for a risk score from 1 to 10, not only a class.

Prompt:

```text
Input: P(phishing) from predict_proba, numpy array in [0, 1].

1. risk_score(p) = 1 + 9 * p. Raise ValueError if p is outside [0, 1] or NaN.
2. risk_level(score): "low" for [1, 4), "medium" for [4, 7), "high" for [7, 10].
   Bounds must come from a constant in config.py, not hard-coded.
3. classification_metrics(y_true, y_proba, threshold=0.5) returning accuracy,
   precision, recall, F1, ROC AUC, Brier and log loss.
4. risk_level_table: count and real phishing rate per level.

Do not recalibrate the probabilities here. Write pytest tests for the bounds
(score 4.0 is medium, 7.0 is high, 10.0 is high).
```

What we kept: `src/phishing/risk.py`, `src/phishing/evaluation.py` and their tests.
What we changed: the first `risk_level` used `pd.cut` with `right=True`, so 4.0 was "low".
Our boundary test caught it and we used `np.searchsorted(..., side="right")`.

## 6. Error analysis (Charlotte Huon de Kermadec, week 3)

Context: the final soft vote made 39 errors on the validation split (23 FN, 16 FP).
We wanted to understand them without inventing explanations.

Prompt:

```text
Here are the 8 worst false negatives and 8 worst false positives of our model
(url, probability, domain_age, page_rank, web_traffic, google_index).

Group them in categories. For each category:
- say what is measured in the table and what is a hypothesis
- propose one check we can run on the data to confirm or reject it
Do not generalise from 16 rows to the whole dataset.
Do not use the test split, it is locked until week 4.
```

What we kept: the categories in section 5 of the report (phishing on trusted platforms,
old hacked sites, user content, negative `domain_age`).
What we checked: the LLM said "the model is biased against .ru domains". This was based on
one row, so we removed it. For negative `domain_age` (WHOIS failure) we wrote the check to
compare the error rate when `domain_age < 0`.
