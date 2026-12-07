Telco Customer Churn Prediction
Project Overview
This project predicts whether a telecom customer is likely to churn (leave the company) using Machine Learning techniques.

The project includes:

Data Cleaning and Preprocessing
Exploratory Data Analysis (EDA)
Feature Engineering
Multiple Machine Learning Models
Hyperparameter Tuning
KNN From Scratch
Feature Selection
Streamlit Application
Dataset
Dataset: Telco Customer Churn Dataset

Target Variable:

Churn

0 = No
1 = Yes
Original Dataset Size:

7043 rows 21 columns

After Data Cleaning:

7032 rows 20 columns

Data Preprocessing
Steps performed:

Converted TotalCharges to numeric
Removed missing values
Removed customerID
Encoded categorical features
Standardized numerical features
Applied train-test split (80/20)
Models Implemented
Logistic Regression
K-Nearest Neighbors (KNN)
Decision Tree
Random Forest
Support Vector Machine (SVM)
Best Model
Logistic Regression

Results:

Accuracy: 80.38%
Precision: 64.76%
Recall: 57.49%
F1 Score: 60.91%
Additional Experiments
Hyperparameter Tuning
Best K value:

K = 11

Best F1 Score:

0.5586

Scaling Experiment
KNN Without Scaling: F1 = 0.4808

KNN With Scaling: F1 = 0.5586

Feature Selection
Method: SelectKBest (chi-square)

Top Features:

tenure
MonthlyCharges
TotalCharges
InternetService_Fiber optic
Contract_Two year
PaymentMethod_Electronic check
KNN From Scratch
Implemented using NumPy without using sklearn KNN implementation.

Streamlit Application
Features:

Churn Prediction
Churn Probability
Risk Score
Customer Risk Classification
Technologies Used
Python
Pandas
NumPy
Scikit-Learn
Matplotlib
Seaborn
Streamlit
Author:
Ayah Radi Abu Laymoon