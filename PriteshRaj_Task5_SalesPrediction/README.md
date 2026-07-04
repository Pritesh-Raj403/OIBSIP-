# Task 5 — Sales Prediction Using Python

**OIBSIP | Data Science Internship | Pritesh Raj**

## Objective
Build a regression model that predicts product sales based on advertising spend across TV, Radio, and Newspaper channels.

## Dataset
Classic "Advertising" dataset (`Advertising.csv`) — 200 records of advertising budget (in thousands of $) across three media channels vs. resulting sales (in thousands of units).

## Approach
1. Loaded data, checked for nulls, ran descriptive statistics.
2. EDA: pairplot of all features, individual scatter plots (Sales vs TV/Radio/Newspaper).
3. Correlation heatmap across all variables.
4. Train/test split (80/20).
5. Trained Linear Regression (baseline) and Random Forest Regressor.
6. Evaluated using MAE, RMSE, R² score.
7. Residual plot for the best model.
8. Interpreted which advertising channel drives sales the most, using coefficients/feature importance.

## Tech Stack
Python, pandas, scikit-learn, matplotlib, seaborn, Jupyter Notebook

## Files
- `Advertising.csv` — dataset
- `Task5_Sales_Prediction.ipynb` — full notebook with code, visualisations, and outputs

## How to Run
```bash
pip install pandas scikit-learn matplotlib seaborn jupyter
jupyter notebook Task5_Sales_Prediction.ipynb
```

## Result
TV advertising spend showed the strongest positive relationship with sales, followed by Radio; Newspaper spend had negligible impact. See notebook for full metrics (MAE/RMSE/R²) and residual analysis.
