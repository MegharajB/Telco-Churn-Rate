# Telco Customer Churn Prediction

End-to-end machine learning pipeline predicting customer churn and identifying key retention drivers.

## Tools & Methods Used
- **Python, Pandas, scikit-learn**
- Data cleaning (`TotalCharges` coercion and null handling for `tenure = 0`), dropping `customerID`
- One-hot encoding (`pd.get_dummies(drop_first=True, dtype=int)`) and feature scaling (`StandardScaler`)
- Stratified 80/20 train-test split
- `LogisticRegression` (default baseline vs. `class_weight='balanced'`)

## Results Achieved
- **Baseline Logistic Regression:** 81% accuracy, 57% churn recall, 66% churn precision, **0.8418 ROC-AUC**
- **Balanced Logistic Regression:** 74% accuracy, **79% churn recall**, 51% churn precision, **0.8414 ROC-AUC**
- Boosted churn detection recall from **57% to 79%** (+22 percentage points)

## Key Business Insights
- **Top Churn Drivers:** `InternetService_Fiber optic`, `TotalCharges`, `StreamingMovies_Yes`, `StreamingTV_Yes`
- **Top Retention Drivers:** `tenure`, `Contract_Two year`, `Contract_One year`, `OnlineSecurity_Yes`
- **Recommendation:** Target month-to-month Fiber optic customers early in their tenure with 1- or 2-year contract incentives and bundled `OnlineSecurity`.
