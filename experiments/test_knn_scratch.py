import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from implementations.knn_scratch import KNNFromScratch

# Load Data
df = pd.read_csv("../data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Cleaning
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

df = df.dropna()
df = df.drop("customerID", axis=1)

# Target Encoding
df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

# Features and Target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Encoding
X_train = pd.get_dummies(X_train, drop_first=True)
X_test = pd.get_dummies(X_test, drop_first=True)

X_train, X_test = X_train.align(
    X_test,
    join="left",
    axis=1,
    fill_value=0
)

# Scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Use only first 500 test samples
X_test_small = X_test_scaled[:500]
y_test_small = y_test.iloc[:500]

# KNN From Scratch
model = KNNFromScratch(k=11)

model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_small)

print("Accuracy :", accuracy_score(y_test_small, y_pred))
print("Precision:", precision_score(y_test_small, y_pred))
print("Recall   :", recall_score(y_test_small, y_pred))
print("F1 Score :", f1_score(y_test_small, y_pred))