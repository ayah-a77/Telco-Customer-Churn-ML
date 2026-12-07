import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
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

# X and y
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

# Remove negative values for chi2
X_train_chi = X_train.copy()
X_test_chi = X_test.copy()

# Feature Selection
selector = SelectKBest(
    score_func=chi2,
    k=10
)

X_train_selected = selector.fit_transform(
    X_train_chi,
    y_train
)

X_test_selected = selector.transform(
    X_test_chi
)

# Scaling
scaler = StandardScaler()

X_train_selected = scaler.fit_transform(
    X_train_selected
)

X_test_selected = scaler.transform(
    X_test_selected
)

# Logistic Regression
model = LogisticRegression(max_iter=1000)

model.fit(X_train_selected, y_train)

y_pred = model.predict(X_test_selected)

print("F1 Score:", f1_score(y_test, y_pred))

selected_features = X_train.columns[
    selector.get_support()
]

print("\nSelected Features:")
print(selected_features)