import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Load Data
df = pd.read_csv("../data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Data Cleaning
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

df = df.dropna()

# Remove customerID
df = df.drop("customerID", axis=1)

# Target Encoding
df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

# Features and Target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# One-Hot Encoding
X = pd.get_dummies(
    X,
    drop_first=True
)

# Scaling
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# Train Best Model
model = LogisticRegression(
    max_iter=1000
)

model.fit(X_scaled, y)

# Save files
joblib.dump(
    model,
    "../models/logistic_model.pkl"
)

joblib.dump(
    scaler,
    "../models/scaler.pkl"
)

joblib.dump(
    X.columns.tolist(),
    "../models/features.pkl"
)

print("Model saved successfully!")