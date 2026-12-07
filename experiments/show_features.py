import joblib

features = joblib.load("../models/features.pkl")

for feature in features:
    print(feature)