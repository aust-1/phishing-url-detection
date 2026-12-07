# Experiments

Scripts run to choose the model of `notebooks/v2_best_model.ipynb`, kept as they were run
(they are not checked by ruff). Each script reads the train and validation splits through
`exp.py`; the test split is never read here.

Run from the repository root, after `make_splits.py` and `pip install -e ".[experiments]"`:

```bash
python experiments/r1.py            # then r1b.py, r2.py extra, r2.py tfidf, ...
python experiments/r3_tune.py lgbm all+extra+tfidf 20   # model, features, minutes
```

| Script                | Track                                                                                 |
| --------------------- | ------------------------------------------------------------------------------------- |
| `exp.py`              | harness: 5-fold cross-validation on train, validation score, log in `out/results.csv` |
| `urlfe.py`            | first versions of the URL features, TF-IDF and stacking (now `phishing.url_text`)     |
| `r1.py`, `r1b.py`     | 14 baseline models, feature subsets, first domain-grouped folds                       |
| `r2.py`               | 70 extra lexical features, character and word TF-IDF                                  |
| `r2b.py`              | out-of-fold stacked TF-IDF probability                                                |
| `r2c.py`              | domain leakage: inner and outer folds grouped by registered domain                    |
| `r4_text.py`, `r5.py` | variants of the text model (words, host/path, linear SVM)                             |
| `r3_tune.py`          | Optuna tuning (cross-validated log loss), results in `out/best_*.json`                |
| `models.py`, `r6.py`  | tuned boosting models and soft vote                                                   |
| `r7.py`               | URL-only model, ExtraTrees, stacking, domain target encoding                          |
| `r8.py`               | repeated 3 × 5 cross-validation of the finalists                                      |

## Log

Every row is measured the same way: 5-fold cross-validation on the train split only
(3 repetitions for the last three rows), then the model is trained on the train split and
evaluated on the validation split. "By domain": folds with no shared domain. "81 dataset
feat.": the 87 dataset features minus the 6 constant ones. "Extra": the 70 features of
`phishing.url_text`. "Tuned" hyperparameters come from Optuna (cross-validated log loss on
the train split).

| Model                                             | Features                                 | CV accuracy | CV AUC | CV Brier | CV accuracy by domain | Validation accuracy |
| ------------------------------------------------- | ---------------------------------------- | ----------- | ------ | -------- | --------------------- | ------------------- |
| Majority class                                    | 81 dataset feat.                         | 50.01 %     | 0.4999 | 0.2500   |                       | 49.97 %             |
| Gaussian Naive Bayes                              | 81 dataset feat.                         | 64.85 %     | 0.6585 | 0.3508   |                       | 65.25 %             |
| Decision tree                                     | 81 dataset feat.                         | 92.96 %     | 0.9611 | 0.0565   |                       | 94.75 %             |
| k-nearest neighbours (k=15)                       | 81 dataset feat.                         | 93.32 %     | 0.9805 | 0.0502   |                       | 94.46 %             |
| Logistic regression                               | 81 dataset feat.                         | 94.31 %     | 0.9852 | 0.0426   |                       | 95.34 %             |
| Multilayer perceptron (128, 64)                   | 81 dataset feat.                         | 95.54 %     | 0.9887 | 0.0346   |                       | 96.21 %             |
| RBF kernel SVM                                    | 81 dataset feat.                         | 95.80 %     | 0.9894 | 0.0323   |                       | 96.21 %             |
| ExtraTrees                                        | 81 dataset feat.                         | 96.37 %     | 0.9935 | 0.0324   |                       | 96.97 %             |
| Random forest                                     | 81 dataset feat.                         | 96.60 %     | 0.9934 | 0.0325   |                       | 96.73 %             |
| CatBoost                                          | 81 dataset feat.                         | 96.64 %     | 0.9935 | 0.0260   |                       | 97.32 %             |
| HistGradientBoosting                              | 81 dataset feat.                         | 96.72 %     | 0.9934 | 0.0265   |                       | 97.38 %             |
| XGBoost                                           | 81 dataset feat.                         | 96.84 %     | 0.9938 | 0.0254   |                       | 97.14 %             |
| LightGBM                                          | 81 dataset feat.                         | 97.12 %     | 0.9943 | 0.0245   | 95.12 %               | 97.38 %             |
| LightGBM                                          | 26 feat. recomputable from the URL       | 86.79 %     | 0.9447 | 0.0938   |                       | 85.83 %             |
| LightGBM                                          | URL features                             | 91.36 %     | 0.9711 | 0.0642   |                       | 91.72 %             |
| LightGBM                                          | URL + content                            | 94.29 %     | 0.9850 | 0.0432   |                       | 94.58 %             |
| LightGBM                                          | content + external                       | 95.00 %     | 0.9871 | 0.0393   |                       | 95.45 %             |
| LightGBM                                          | URL + external                           | 96.94 %     | 0.9932 | 0.0258   |                       | 97.08 %             |
| TF-IDF words + log. reg.                          | raw URL                                  | 92.24 %     | 0.9706 | 0.0614   |                       | 93.12 %             |
| TF-IDF characters 2-6 + log. reg.                 | raw URL                                  | 92.85 %     | 0.9804 | 0.0533   |                       | 93.88 %             |
| TF-IDF characters 1-5 + log. reg.                 | raw URL                                  | 93.00 %     | 0.9813 | 0.0518   |                       | 94.29 %             |
| TF-IDF characters + words                         | raw URL                                  | 94.05 %     | 0.9830 | 0.0459   | 91.01 %               | 94.58 %             |
| Calibrated linear SVM, TF-IDF                     | raw URL                                  | 94.14 %     | 0.9825 | 0.0458   | 91.04 %               | 94.40 %             |
| TF-IDF host / path / words                        | raw URL                                  | 94.36 %     | 0.9849 | 0.0429   | 91.04 %               | 94.93 %             |
| LightGBM                                          | recomputable + 70 extra feat.            | 92.09 %     | 0.9752 | 0.0586   |                       | 92.48 %             |
| Tuned LightGBM                                    | recomputable + extra + TF-IDF (URL only) | 94.62 %     | 0.9873 | 0.0399   | 92.39 %               | 95.51 %             |
| LightGBM                                          | 81 + 70 extra feat.                      | 97.16 %     | 0.9945 | 0.0228   | 95.61 %               | 97.38 %             |
| CatBoost                                          | 81 + 70 extra feat.                      | 96.84 %     | 0.9938 | 0.0248   |                       | 97.49 %             |
| LightGBM                                          | 81 + stacked TF-IDF                      | 97.47 %     | 0.9963 | 0.0203   |                       | 97.84 %             |
| LightGBM                                          | 81 + extra + TF-IDF (random inner folds) | 97.61 %     | 0.9963 | 0.0198   | 96.46 %               | 98.02 %             |
| LightGBM                                          | 81 + extra + TF-IDF (domain inner folds) | 97.71 %     | 0.9963 | 0.0194   | 96.45 %               | 97.96 %             |
| LightGBM                                          | 81 + extra + TF-IDF host/path            | 97.69 %     | 0.9960 | 0.0197   | 96.12 %               | 98.02 %             |
| Tuned LightGBM                                    | + domain target encoding                 | 97.65 %     | 0.9963 | 0.0185   | 96.66 %               | 97.73 %             |
| Tuned CatBoost                                    | 81 + extra + TF-IDF                      | 97.52 %     | 0.9961 | 0.0196   |                       | 97.67 %             |
| Tuned XGBoost                                     | 81 + extra + TF-IDF                      | 97.70 %     | 0.9962 | 0.0185   |                       | 97.84 %             |
| Tuned LightGBM                                    | 81 + extra + TF-IDF                      | 97.67 %     | 0.9962 | 0.0187   |                       | 97.90 %             |
| Stacking (log. reg. on 4 models)                  | 81 + extra + TF-IDF                      | 97.81 %     | 0.9958 | 0.0185   |                       | 97.78 %             |
| Vote LightGBM + XGBoost + CatBoost + ExtraTrees   | 81 + extra + TF-IDF                      | 97.73 %     | 0.9963 | 0.0183   | 96.76 %               | 97.61 %             |
| **Vote LightGBM + XGBoost + CatBoost (selected)** | 81 + extra + TF-IDF                      | 97.73 %     | 0.9963 | 0.0183   | 96.76 %               | 97.73 %             |

Takeaways:

- boosting models lead from the start; logistic regression is almost 3 points behind;
- adding the 7 external features to the URL features takes LightGBM from 91.4 % to 96.9 %;
- the addition that matters most is the stacked TF-IDF probability (+0.5 point with random
  folds, +0.8 point with domain-grouped folds, compared with the 81 + 70 features);
- hyperparameter tuning and ensembles mostly improve the Brier score;
- domain target encoding adds nothing beyond TF-IDF: we do not keep it;
- above 97.7 %, differences are within noise (about ±0.2 point between repetitions).
