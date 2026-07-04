# Task 1 — Iris Flower Classification

**OIBSIP | Data Science Internship | Pritesh Raj**

## Objective
Train a machine learning classification model to identify the species of an iris flower (Setosa, Versicolor, or Virginica) using its physical measurements.

## Dataset
Built-in `Iris` dataset from `sklearn.datasets` — 150 samples, 4 features (sepal length/width, petal length/width), 3 balanced classes.

## Approach
1. Loaded data and performed EDA (shape, dtypes, null check, descriptive stats).
2. Visualised feature distributions using pairplots and boxplots, grouped by species.
3. Discussed feature selection — petal length/width found to be the most discriminative.
4. Split data 80/20 (stratified).
5. Trained 4 classifiers: Logistic Regression, K-Nearest Neighbours, Decision Tree, Random Forest.
6. Evaluated all models with accuracy, confusion matrix, and classification report.
7. Identified the best-performing model.

## Tech Stack
Python, pandas, scikit-learn, matplotlib, seaborn, Jupyter Notebook

## Files
- `Task1_Iris_Flower_Classification.ipynb` — full notebook with code, visualisations, and outputs

## How to Run
```bash
pip install pandas scikit-learn matplotlib seaborn jupyter
jupyter notebook Task1_Iris_Flower_Classification.ipynb
```

## Result
All models achieved high accuracy (93–100%) due to the strong separability of the Iris classes on petal measurements. See notebook for the exact best-performing model and its justification.
