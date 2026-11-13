# Used-Vehicle ML: Price Regression and "Sells On Schedule" Classification

Two end-to-end machine-learning studies on the same dataset of 1,815 used-vehicle listings (18 variables): one predicts **selling price**, the other predicts whether a vehicle **sells on schedule**.

| Notebook | Task | Key result (held-out test set) |
|---|---|---|
| [`01_price_regression.ipynb`](notebooks/01_price_regression.ipynb) | Regression: predict `SELLING_PRICE` | Linear regression, **R² ≈ 0.93**, MAE ≈ $2,531; train and test metrics close (no sign of overfitting) |
| [`02_on_schedule_classification.ipynb`](notebooks/02_on_schedule_classification.ipynb) | Imbalanced binary classification (17% "late") | Tuned decision tree, macro F1 0.518 (95% bootstrap CI 0.465–0.569) vs. 0.454 for the majority-class baseline |

## What this project shows

- **Data quality work:** missing values, duplicates, impossible values (negative mileage, future model years), inconsistent category labels, IQR outlier checks.
- **Leak-free preprocessing:** a single scikit-learn `Pipeline` / `ColumnTransformer` (imputation, scaling, one-hot encoding) fit inside cross-validation only.
- **Honest evaluation on imbalanced data:** a majority-class baseline that scores 83% accuracy while finding no late vehicles; macro F1, class-specific recall, ROC-AUC and bootstrap confidence intervals instead.
- **Model comparison and tuning:** decision tree, logistic regression and k-NN, tuned with stratified 5-fold CV; the test set is used once.
- **Interpretation:** coefficient analysis (mileage, year and condition drive price), chi-square tests on categorical predictors, error analysis by body type, and an ablation showing `BODY_TYPE` alone carries most of the signal.

## Tech

Python · pandas · NumPy · scikit-learn · SciPy · matplotlib · seaborn · Jupyter

## Run it

```bash
pip install -r requirements.txt
jupyter notebook
```

The dataset was provided for the course and is not redistributed here (see [`data/README.md`](data/README.md)). The notebooks are saved with outputs, so all results and charts are viewable on GitHub without running them.

---
*Coursework for MAI101 Machine Learning, Master of AI, Seneca Polytechnic (Fall 2026). Individual assignments by Qianmeng (Laura) Ma.*
