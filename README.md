# Customer Churn Prediction Using Machine Learning

## 1. Project Overview

Customer churn refers to customers discontinuing the services of a company. Predicting churn helps businesses identify customers who may leave and take preventive measures.

The objective of this project is to develop machine learning models that predict whether a telecom customer is likely to churn based on historical customer information.

## 2. Dataset

- Dataset: IBM Telco Customer Churn
- Records: 7,043 customers
- Original features: 20 input columns and 1 target column
- Target variable: `Churn`
- Problem type: Supervised Learning - Binary Classification

The `customerID` column is excluded because it is an identifier rather than a predictive feature.

The dataset CSV is not included in this repository. Download the IBM Telco Customer Churn dataset separately and upload it to the Colab runtime.

## 3. Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Google Colab

## 4. Project Workflow

1. Data loading and inspection
2. Data cleaning and handling missing values
3. Exploratory Data Analysis (EDA)
4. Feature selection and target separation
5. Stratified train-test split
6. Numerical and categorical preprocessing
7. Model training
8. Model evaluation
9. Class imbalance handling using class weights
10. Threshold selection using cross-validation
11. Final model evaluation
12. Model and results saving

## 5. Machine Learning Algorithms

The following classification algorithms were implemented:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

Balanced versions using class weights were also evaluated.

## 6. Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

### Model Comparison

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 80.55% | 65.72% | 55.88% | 60.40% | 0.8419 |
| Decision Tree | 72.89% | 48.96% | 50.53% | 49.74% | 0.6573 |
| Random Forest | 77.79% | 60.34% | 47.59% | 53.21% | 0.8162 |
| Balanced Logistic Regression (0.5) | 73.81% | 50.43% | 78.34% | 61.36% | 0.8413 |
| Balanced Decision Tree | 72.82% | 48.78% | 48.13% | 48.45% | 0.6496 |
| Balanced Random Forest | 78.21% | 61.84% | 46.79% | 53.27% | 0.8192 |
| Balanced Logistic Regression (0.6) | 76.22% | 53.99% | 70.59% | 61.18% | 0.8413 |

## 7. Final Model

Balanced Logistic Regression with a classification threshold of 0.6 was selected as the final model.

The threshold was selected using five-fold stratified cross-validation on the training data, based on the F1-score among the thresholds evaluated.

### Final Test Results

- Accuracy: 76.22%
- Precision: 53.99%
- Recall: 70.59%
- F1-score: 61.18%
- ROC-AUC: 0.8413

The model identifies a substantial proportion of customers who actually churn, while maintaining a balance between precision and recall.

## 8. Project Structure

```text
Customer-Churn-Prediction/
├── Customer_Churn_Prediction.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── models/
│   └── best_model.joblib
└── results/
    ├── model_comparison.csv
    └── visualizations/
