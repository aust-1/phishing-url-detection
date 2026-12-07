# AI_AUDIT

Flaws we found in LLM outputs, how we found them and how we fixed them.
Prompt numbers refer to [PROMPT_LOG.md](PROMPT_LOG.md). Module owners are listed in [CONTRIBUTIONS.md](CONTRIBUTIONS.md).

| #   | Owner                      | Prompt | Flaw                                            | Type                |
| --- | -------------------------- | ------ | ----------------------------------------------- | ------------------- |
| 1   | Eloi Lacour                | 1      | Silent `fillna(0)` in `clean()`                 | Ignored constraint  |
| 2   | Eliott Roussille           | 2      | Wrong domain grouping (`split("/")[2]`)         | Data leakage        |
| 3   | Eliott Roussille           | 3      | In-sample probabilities in the stacking feature | Data leakage        |
| 4   | Camille Leyris             | 4      | Wrong feature definitions given as certain      | Hallucination       |
| 5   | Alexandra de Parcevaux     | 5      | Off-by-one on risk level bounds                 | Bug                 |
| 6   | Charlotte Huon de Kermadec | 6      | Conclusion drawn from one row                   | Over-generalisation |

## 1. Silent imputation in clean() (Eloi Lacour)

Flaw: we asked to raise an error on missing values. The answer added `df = df.fillna(0)`
before the check, with the comment "for safety". The check could never fail.

How we found it: code review before the first commit. We put a NaN in a copy of the file on
purpose and no error was raised.

Fix: removed the `fillna`, kept only `if df.isna().any().any(): raise ValueError(...)`.

Impact: none on the final data (the raw file has no missing value), but `fillna(0)` would have
hidden a bad download and 0 is a real value for many features (for example `domain_age`).

## 2. Wrong domain grouping (Eliott Roussille)

Flaw: the first harness computed the group with `url.split("/")[2]`. So `www.paypal.com`,
`paypal.com` and `fr.paypal.com` were 3 different groups, and URLs with a port or without a
scheme gave strange groups.

How we found it: we counted the validation URLs whose group was also in train: 31 %. By hand
we saw many pairs like `www.x.com` / `x.com`. With the registered domain it was about 48 %.

Fix: `registered_domain()` in `src/phishing/url_text.py`, based on `tldextract` with the
offline public suffix list. All grouped CV now use it.

Impact: with the wrong groups, the domain CV was still optimistic. After the fix the gap
between random CV and domain CV is 0.8 to 1.7 points depending on the model.

## 3. In-sample probabilities in OutOfFoldProba (Eliott Roussille)

Flaw: the first version only defined `fit` and `transform`. Inside a Pipeline, sklearn calls
`fit` then `transform` on the same rows, so the training rows got probabilities from a model
that had seen them. The answer said it was "out-of-fold" but it was not.

How we found it: the stacked LightGBM gave almost 100 % in CV and the `oof_proba` column on
train was almost only 0 or 1. The unit test from prompt 3
(`test_out_of_fold_proba_is_not_fitted_on_the_scored_row`) also failed.

Fix: overrode `fit_transform` to return `cross_val_predict` probabilities with
`StratifiedGroupKFold` by domain, then refit on all rows for `transform`.

Impact: the real gain of the TF-IDF feature is +0.55 point (random CV) and +0.84 (domain CV),
not the +2 to 3 points of the leaking version.

## 4. Wrong feature definitions (Camille Leyris)

Flaw: the LLM gave definitions for several of the 56 URL features as if they were known, for
example `https_token` (it said "1 if the URL uses https"). We have no source code of the dataset.

How we found it: `scripts/check_features.py` compares our values with the dataset values.
`https_token` matched on less than 60 % of the rows. Several others were also under 99 %.

Fix: we kept the rule "portable only if match rate >= 99 %". Only 26 features passed. The
PhishTank model uses only these 26.

Impact: without the check, the PhishTank test would have used features computed differently
from the training ones, so the results would not mean anything.

## 5. Off-by-one on risk levels (Alexandra de Parcevaux)

Flaw: `risk_level` used `pd.cut(score, bins=[1, 4, 7, 10], right=True)`. So 4.0 was "low"
instead of "medium", 7.0 was "medium" instead of "high", and 1.0 gave NaN.

How we found it: the boundary test we asked for in prompt 5 (`test_levels_edges` in
`tests/test_risk.py`) failed on 4.0, 7.0 and 1.0.

Fix: thresholds read from `config.RISK_LEVELS` and `np.searchsorted(thresholds, s, side="right") - 1`.
Added a check that scores are in [1, 10].

Impact: small in counts (few URLs exactly on a bound) but the risk table must follow the
definition given in the README.

## 6. Conclusion from one row (Charlotte Huon de Kermadec)

Flaw: in the error analysis the LLM wrote "the model is biased against .ru domains". In the 16
rows we gave, only one false positive was a `.ru` domain (`goldcompass.ru`).

How we found it: we checked the claim against the table. One row cannot show a bias, and the
same row also has `domain_age = -2`, which is a better explanation.

Fix: removed the claim. We kept the hypothesis about negative `domain_age` (WHOIS failure)
and wrote it as a hypothesis with a check to run (error rate when `domain_age < 0`).

Impact: avoids a false statement in the report. All explanations in section 5 of the report
are now marked as hypotheses.
