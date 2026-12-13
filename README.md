# SUPERVISED_LEARNING_EXAM_HOUSE-PRICE_PREDICTION-REGRESSION

# House Price Prediction — Supervised Learning Regression

A supervised machine-learning project that explores residential property data, preprocesses it, engineers useful features, trains regression models, evaluates predictions, interprets model behavior, and saves a reusable prediction pipeline.

> **Important evaluation note:** The notebook's printed Linear Regression result is RMSE = $0, MAE = $0, and R² = 1.0000. Its feature-importance output includes `SalePrice_log`, a transformed version of the target. This is target leakage and makes the perfect score and current “best model” selection invalid. Remove any target-derived column from `X`, rebuild the preprocessing pipeline, and rerun all evaluations before presenting the model as production-ready.

## Business Objective

Estimate a property's sale price from its physical characteristics, quality, age, facilities, and location-related attributes. Reliable estimates can support real-estate valuation, listing-price guidance, buyer/seller decisions, and comparison of similar properties.

## Dataset

- **Dataset:** House Prices / Ames housing training data (`train.csv`)
- **Target:** `SalePrice` — final sale price (numeric, regression)
- **Raw data shape observed in notebook:** 1,460 rows × 81 columns
- **Data types:** Numeric and categorical property attributes
- **Examples of source columns:** `OverallQual`, `GrLivArea`, `TotalBsmtSF`, `1stFlrSF`, `2ndFlrSF`, `GarageArea`, `PoolArea`, `YearBuilt`, `YearRemodAdd`, `YrSold`, `Neighborhood`, and `SalePrice`
- **Input file:** `train.csv` (the notebook initially loads it from `/content/train.csv` in Google Colab)

The dataset describes homes and their sale transactions. It is not a live market feed; conclusions are limited to the dataset's time period and geography.

## Workflow

### 1. Exploratory Data Analysis

- Inspect the first rows, dimensions, data types, descriptive statistics, and missing-value counts/percentages.
- Examine target distribution and correlations.
- Visualize relationships between sale price and living area, basement area, garage area, overall quality, and neighborhood.
- Identify unusual large-living-area observations and compare neighborhood median prices.

### 2. Data Cleaning

- Drop columns with more than 80% missing values, as specified in the notebook.
- For categorical columns where missingness means the facility is absent (e.g., pool, fence, alley, fireplace, garage, basement), fill with `None`.
- Fill designated numeric absence columns (e.g., garage/basement area or counts and masonry veneer area) with zero.
- Fill remaining numeric missing values with the median and remaining categorical missing values with the most frequent value.
- Inspect the specified large-area/low-price observations (`GrLivArea > 4000` and `SalePrice < 300000`). The notebook's written task says remove two rows; verify the actual mask count in the run rather than assuming it.

### 3. Feature Engineering

The notebook creates:

| Feature | Definition | Intended meaning |
|---|---|---|
| `TotalSF` | `TotalBsmtSF + 1stFlrSF + 2ndFlrSF` | Combined basement and above-ground floor area |
| `HouseAge` | `YrSold - YearBuilt` | Age of property at sale |
| `RemodAge` | `YrSold - YearRemodAdd` | Time since last remodeling at sale |
| `HasGarage` | 1 when `GarageArea > 0`, otherwise 0 | Presence of a garage |
| `HasPool` | 1 when `PoolArea > 0`, otherwise 0 | Presence of a pool |

### 4. Encoding and Scaling

- Ordinal encode quality categories (`ExterQual`, `KitchenQual`, `BsmtQual`, `FireplaceQu`) using ordered levels from `None` through `Ex`.
- One-hot encode nominal categorical columns with at most 10 unique values.
- Encode `Neighborhood` ordinally in the current notebook pipeline (this imposes an artificial ordering; consider one-hot or leakage-safe target encoding instead).
- Apply `log1p` to continuous numeric features with skewness greater than 0.75, then standardize.
- Standardize other continuous numeric features; preserve binary indicators.
- Use `ColumnTransformer` and `Pipeline` to package transformations with estimators.

### 5. Target and Split

- Transform target using `y_log = log1p(SalePrice)` for training.
- Split 80% training / 20% testing with `random_state=42`.
- Notebook output: 1,168 training rows and 292 test rows.
- Convert predicted log prices back to the original currency scale with `expm1` before computing price-scale metrics.

## Models Evaluated

- Linear Regression (baseline)
- Ridge Regression (`RidgeCV`, alpha candidates: 0.01, 0.1, 1, 10, 100)
- Lasso (`LassoCV`, alpha candidates: 0.0001, 0.001, 0.01, 0.1, 1; `max_iter=10000`)
- Random Forest Regressor
- XGBoost Regressor

The notebook compares RMSE, MAE, R², five-fold cross-validation RMSE, and training time. It also plots actual versus predicted values and residual diagnostics.

## Results Recorded in the Notebook (Not Yet Trustworthy)

| Model | Test RMSE | Test MAE | Test R² | 5-fold CV RMSE |
|---|---:|---:|---:|---:|
| Linear Regression | $0.00 | $0.00 | 1.0000 | $0.00 |
| Ridge | $3.58 | $2.19 | 1.0000 | $5.47 |
| Lasso | $32.90 | $17.38 | 1.0000 | $27.55 |
| Random Forest | $9,880.87 | $1,272.94 | 0.9873 | $6,301.41 |
| XGBoost | $10,265.10 | $2,989.77 | 0.9863 | $6,561.69 |

The table is transcribed from notebook output. The extraordinarily low linear/Ridge/Lasso errors and the appearance of `SalePrice_log` in the selected features are strong evidence of target leakage or a pipeline construction issue. Do **not** claim Linear Regression is genuinely superior until the input matrix is verified to contain no target or target-derived columns and all preprocessing is fit only on training folds.

## Model Interpretation

The notebook attempts to report the top five features using absolute coefficients for linear models or feature importance for tree models, and includes optional SHAP summary and individual waterfall plots for XGBoost. The current reported top feature is `SalePrice_log`, which is leakage—not a valid property predictor. After fixing the pipeline, review valid features such as overall quality, above-ground living area, total usable area, neighborhood, and garage characteristics; confirm their ranking from freshly computed model outputs rather than assuming it.

## Residual Analysis

The notebook creates:

- Residuals versus fitted values (patterns or widening spread may indicate nonlinearity/heteroscedasticity)
- Residual histogram
- Normal Q-Q plot (tail deviations indicate non-normal residuals)
- Actual-versus-predicted scatter plot

## Saving and Inference

The notebook saves the fitted preprocessing/model pipeline as `house_price_model.pkl` using `joblib`, reloads it, and demonstrates predictions on five test rows. Because the current selected model may contain leakage, regenerate this artifact only after correcting and validating the full pipeline.

Example loading:

```python
import joblib
import numpy as np

pipeline = joblib.load("house_price_model.pkl")
log_predictions = pipeline.predict(new_properties)
price_predictions = np.expm1(log_predictions)
```

`new_properties` must contain the same raw input columns expected by the saved pipeline, excluding `SalePrice` and every target-derived field.

## Repository Contents

Suggested project layout:

```text
.
├── README.md
├── SUPERVISED_LEARNING_EXAM_TRAIN.ipynb
├── train.csv                 # source dataset (not necessarily committed)
├── train_cleaned.csv         # cleaned output generated by notebook
└── house_price_model.pkl     # saved fitted pipeline (after leakage correction)
```

Generated files may be absent until the notebook cells are executed. Avoid committing private, licensed, or unnecessarily large datasets and model artifacts; document how to obtain them instead.

## Requirements

Python 3.10+ (verify compatibility with installed package versions):

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy joblib xgboost shap
```

## Run the Project

1. Place `train.csv` in the notebook's expected location or update the loading path.
2. Open the notebook in Jupyter or Google Colab.
3. Run cells in order.
4. **Before final evaluation:** ensure `X = df.drop(columns=["SalePrice", "SalePrice_log"], errors="ignore")` and verify no target-derived feature remains; preferably split first and fit all learned preprocessing only within the training pipeline.
5. Re-run model comparison, cross-validation, feature interpretation, residual plots, and serialization.
6. Record corrected metrics and valid feature importances in this README.

## Limitations and Production Next Steps

- Historical dataset may not reflect current market prices, inflation, or local demand.
- Ordinal encoding of nominal neighborhoods can introduce false ordering.
- A single random split is not enough; use robust cross-validation and, where appropriate, time-based validation.
- Correct target leakage and audit feature provenance.
- Collect more recent and geographically diverse transactions, evaluate ensembles/stacking, and tune hyperparameters (e.g., Bayesian optimization) using validation folds only.
- Monitor drift, prediction errors, and calibration after deployment; retrain on a schedule and retain human valuation review for unusual properties.

## License / Data Attribution

Add the original dataset source, terms of use, and project license here before public GitHub publication. Do not assume the data is unrestricted simply because it is available for download.

AUTHOR

PATHAN SAHIL
