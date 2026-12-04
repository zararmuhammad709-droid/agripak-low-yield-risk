# AgriPak Farms: Low-Yield Risk Prediction

Machine learning project that flags fields at risk of a low yield before harvest, so AgriPak Farms can act in time.

- **Week 1:** repository setup, data cleaning, reproducible train-test split, baseline model, leakage sanity check.
- **Week 2:** honest comparison of five models with stratified 5-fold cross-validation, and selection of the project model.

## Repository structure

```
agripak-low-yield-risk/
├── data/
│   ├── crop_data.csv          # raw dataset (50,000 rows)
│   ├── crop_data_clean.csv    # cleaned dataset
│   ├── train.csv              # 80% training split
│   ├── test.csv               # 20% test split
│   └── leakage_report.csv     # correlation of each feature with the target
├── results/
│   └── model_comparison.csv   # CV and test scores for all five models
├── src/
│   ├── data_prep.py           # load and clean
│   ├── split_data.py          # stratified train-test split
│   ├── train_baseline.py      # Logistic Regression baseline (Week 1)
│   ├── leakage_check.py       # leakage sanity check
│   └── compare_models.py      # five-model cross-validation comparison (Week 2)
├── notebooks/
├── requirements.txt
├── LICENSE
└── README.md
```

## How to run the pipeline

```bash
pip install -r requirements.txt
python src/data_prep.py
python src/split_data.py
python src/train_baseline.py
python src/leakage_check.py
python src/compare_models.py
```

Run the commands from the project root, in this order. `compare_models.py` takes a few minutes because it cross-validates five models (the SVM is the slowest).

## Dataset

`crop_data.csv` has 50,000 rows and 10 columns. The target is `low_yield_risk` (1 = low yield, 0 = not). About 35% of rows are 1.

| Type | Columns |
|---|---|
| Categorical | region, soil_type, crop, weather_condition |
| Numeric | rainfall_mm, temperature_c, days_to_harvest |
| Binary | fertilizer_used, irrigation_used |

## Cleaning decisions

| Check | Finding | Decision |
|---|---|---|
| Column names | Already consistent | Strip spaces and lowercase anyway, for safety |
| Duplicate rows | 0 found | Script drops exact duplicates if any appear |
| Missing values | 0 found | Numeric: fill with median. Categorical: fill with mode. Rows missing the target are dropped. |
| Text columns | Clean | Strip whitespace and standardise capitalisation |
| Data types | Binary columns stored as integers | Cast binary columns and target to int, categoricals to string |
| Value ranges | Rainfall 100 to 1000 mm, temperature 15 to 40 C, days to harvest 60 to 149 | Script asserts rainfall is non-negative and binary columns are only 0/1 |

Result: 50,000 rows before cleaning and 50,000 after. The dataset was already clean, and the script is written to handle problems if they appear in future data.

## Train-test split

- 80% train (40,000 rows) and 20% test (10,000 rows)
- Stratified on `low_yield_risk`, with a fixed random seed of 42
- Target rate is 0.3500 in both the train and test sets
- Reproducible: running `src/split_data.py` always produces the same split

## Week 1 baseline model

Logistic Regression in a scikit-learn Pipeline. Numeric columns are scaled and categorical columns are one-hot encoded, with both fitted on the training data only.

| Metric | Test score |
|---|---|
| Accuracy | 0.9187 |
| Precision | 0.8886 |
| Recall | 0.8777 |
| F1 | 0.8831 |

For reference, always predicting "no low-yield risk" would give 0.6500 accuracy, so the baseline is well above the majority-class benchmark.

## Leakage findings

I computed the correlation of every feature (categoricals one-hot encoded) with `low_yield_risk` and flagged any column with an absolute correlation above 0.9.

**Flagged columns: none.** The highest correlations were:

| Feature | Correlation | Verdict | Reason |
|---|---|---|---|
| rainfall_mm | -0.6364 | Genuine predictor | Known before harvest. More rain means lower risk, which makes agronomic sense. |
| fertilizer_used | -0.3342 | Genuine predictor | A farm decision made before harvest. Fertilizer lowers risk. |
| irrigation_used | -0.2662 | Genuine predictor | A farm decision made before harvest. Irrigation lowers risk. |
| temperature_c | -0.0685 | Genuine predictor (weak) | Weather measurement available before harvest. |
| days_to_harvest | 0.0027 | Not leakage | Essentially uncorrelated with the target. |

All other features have an absolute correlation below 0.01.

**Caveat:** a pairwise correlation scan only catches strong single-feature leakage. It does not detect leakage that works through combinations of features, so this check will be revisited in later weeks.

## Week 2: Model comparison

Five scikit-learn models were compared using the same cleaned data and the same 80/20 split as Week 1. Every model uses the same preprocessing pipeline (scaling, one-hot encoding), fitted inside each cross-validation fold so nothing leaks from the validation folds.

- **Cross-validation:** stratified 5-fold (shuffled, seed 42) on the **training set only**. Mean and standard deviation are reported.
- **Test scores:** each model is then fitted on the full training set and scored **once** on the untouched test set.
- **Models:** Logistic Regression, Decision Tree, Random Forest (200 trees), Gradient Boosting, and SVM (RBF kernel). All use default settings except where noted, with no tuning, so the comparison is fair.

Full numbers are saved in `results/model_comparison.csv`.

### Cross-validation results (mean ± std, 5 folds, training set)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.9208 ± 0.0024 | 0.8936 ± 0.0033 | 0.8784 ± 0.0071 | 0.8859 ± 0.0037 |
| Gradient Boosting | 0.9193 ± 0.0024 | 0.8886 ± 0.0062 | 0.8799 ± 0.0070 | 0.8842 ± 0.0034 |
| SVM (RBF) | 0.9175 ± 0.0024 | 0.8927 ± 0.0027 | 0.8689 ± 0.0099 | 0.8806 ± 0.0042 |
| Random Forest | 0.9151 ± 0.0025 | 0.8917 ± 0.0042 | 0.8621 ± 0.0085 | 0.8767 ± 0.0041 |
| Decision Tree | 0.8838 ± 0.0034 | 0.8306 ± 0.0020 | 0.8392 ± 0.0114 | 0.8348 ± 0.0059 |

### Test-set results (10,000 held-out rows)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.9187 | 0.8886 | 0.8777 | 0.8831 |
| Gradient Boosting | 0.9183 | 0.8872 | 0.8783 | 0.8827 |
| SVM (RBF) | 0.9184 | 0.8908 | 0.8740 | 0.8823 |
| Random Forest | 0.9171 | 0.8913 | 0.8691 | 0.8801 |
| Decision Tree | 0.8798 | 0.8224 | 0.8374 | 0.8298 |

### Do cross-validation and test scores agree?

Yes, for every model. The largest gap between a CV mean and its test score is about 0.008 (Decision Tree precision), and most gaps are under 0.005. A few gaps, such as Decision Tree precision (0.8306 in CV versus 0.8224 on test), are larger than the fold-to-fold standard devongly. This also suggests that no model is overfitting the training data and that the test set is not unusually easy or hard. The Logistic Regression test scores are identical to the Week 1 baseline, which confirms the split is reproducible.

### What the comparison shows

- The **Decision Tree** is clearly the weakest, about 5 F1 points below the others. This is far larger than the fold-to-fold spread.
- **Logistic Regression, Gradient Boosting and SVM are effectively tied**: their CV F1 scores are within about one standard deviation of each other.
- Random Forest is slightly behind, mostly because of lower recall.

### Selected project model: Logistic Regression

**Which metric matters most for AgriPak: recall (with F1 as a guard).** A missed low-yield field (false negative) means the farm gets no warning and loses yield that action could have protected. A false alarm (false positive) costs an extra field inspection or some extra inputs, which is usually the cheaper mistake. So the model should catch as many truly at-risk fields as possible, while F1 makes sure it is not simply flagging every field. This cost assumption is mine and should be confirmed with AgriPak.

**Why Logistic Regression:**
1. **Best or tied-best on every cross-validated metric that matters.** It has the highest CV F1 (0.8859), accuracy (0.9208) and precision (0.8936). Its CV recall (0.8784) is within 0.0015 of the best (Gradient Boosting, 0.8799), far smaller than the standard deviation of 0.007.
2. **No model is clearly better**, so simplicity and trust decide. Logistic Regression trains in under a second (Gradient Boosting takes about 30 seconds and the SVM about 110 seconds for the same evaluation), and its coefficients can be explained to farmers.
3. **The choice was made on cross-validation, not on the test set.** The test set was used only to confirm the result.

**Limits of this choice:** the models were not tuned, and the top three are statistically close. Gradient Boosting is a close second and may improve with tuning, so it will be revisited in later weeks. Recall can also be raised further by adjusting the decision threshold, which I have not done yet.

## License

MIT