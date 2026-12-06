# Telecom Customer Churn Analysis

An exploratory data analysis and machine learning project that examines customer churn in a telecom dataset and compares several classification models.

## Project Overview

This project explores customer account, service, contract, billing, and tenure information to understand how it relates to churn. The notebook cleans and explores the data, prepares features, trains multiple classifiers, and compares their performance.

## Dataset

The notebook expects a CSV file named `telecom_churn_data.csv` in the project folder. It contains 7,043 customer records and 21 columns, including `Churn`, the target column.

The fields cover:

- Customer attributes, such as gender, senior-citizen status, partner, and dependents
- Services, such as phone, internet, online security, and streaming
- Contract and payment details
- Tenure and monthly and total charges

Before publishing the dataset in a public repository, confirm that you have permission to share it. The file includes a `customerID` column; remove or anonymize it if it can identify real people or accounts.

## Analysis and Modeling

The notebook includes:

1. Missing-value handling and duplicate checks
2. Univariate and churn-focused visualizations
3. A correlation heatmap and outlier processing
4. Categorical feature encoding and feature scaling
5. A train/test split and SMOTE oversampling
6. Comparison of Logistic Regression, KNN, Decision Tree, Random Forest, SVC, Gradient Boosting, and XGBoost
7. Classification metrics: accuracy, precision, recall, F1 score, ROC-AUC, and confusion matrices
8. Random Forest hyperparameter search with GridSearchCV and RandomizedSearchCV

## Results

In the notebook's recorded comparison, Random Forest had the highest F1 score (0.448) and accuracy (0.785) among the initial model runs. Logistic Regression had the highest recall (0.677) and ROC-AUC (0.724). These are exploratory results from the saved notebook run; they may vary with library versions and execution details.

## Requirements

- Python 3.9 or later
- Jupyter Notebook or JupyterLab
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- imbalanced-learn
- xgboost

Install the packages with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost jupyter
```

## Run the Notebook

1. Clone this repository and change into its folder:

   ```bash
   git clone [repository URL]
   cd [repository folder]
   ```

2. Place `telecom_churn_data.csv` beside `MLTask3.ipynb`.
3. Start Jupyter:

   ```bash
   jupyter notebook
   ```

4. Open `MLTask3.ipynb` and run the cells from top to bottom.

## Repository Contents

```text
.
├── MLTask3.ipynb
├── telecom_churn_data.csv  # Include only if you have permission to share it
└── README.md
```

## Notes

This notebook is an educational, exploratory project and is not a production churn-prediction system. Review the preprocessing steps before relying on the reported scores: the current notebook scales and applies SMOTE before splitting the data, which can leak information into the test set, and its IQR calculation uses `Q3 - Q3`. Rework those steps before treating the model comparison as a reliable estimate of performance.

## Author

Rahul P Trivedi


