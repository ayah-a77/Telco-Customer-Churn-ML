import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import f1_score

# Load Data
df = pd.read_csv("../data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Cleaning
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna()
df = df.drop("customerID", axis=1)

# Target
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

# -------------------------------
# KNN WITHOUT SCALING
# -------------------------------

knn_unscaled = KNeighborsClassifier(
    n_neighbors=11
)

knn_unscaled.fit(X_train, y_train)

y_pred_unscaled = knn_unscaled.predict(X_test)

f1_unscaled = f1_score(
    y_test,
    y_pred_unscaled
)

# -------------------------------
# KNN WITH SCALING
# -------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn_scaled = KNeighborsClassifier(
    n_neighbors=11
)

knn_scaled.fit(X_train_scaled, y_train)

y_pred_scaled = knn_scaled.predict(X_test_scaled)

f1_scaled = f1_score(
    y_test,
    y_pred_scaled
)

print("F1 Without Scaling:", round(f1_unscaled, 4))
print("F1 With Scaling   :", round(f1_scaled, 4))