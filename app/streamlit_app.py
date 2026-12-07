import streamlit as st
import pandas as pd
import joblib

# =====================================
# Page Config
# =====================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

# =====================================
# Load Files
# =====================================

model = joblib.load("../models/logistic_model.pkl")
scaler = joblib.load("../models/scaler.pkl")
features = joblib.load("../models/features.pkl")

# =====================================
# Sidebar
# =====================================

with st.sidebar:
    st.header("About Project")

    st.write("""
    Customer Churn Prediction System

    Models Tested:
    • Logistic Regression
    • KNN
    • Decision Tree
    • Random Forest
    • SVM

    Best Model:
    Logistic Regression
    """)

# =====================================
# Title
# =====================================

st.title("📊 Telco Customer Churn Prediction")

st.write(
    "Predict whether a customer is likely to leave the company."
)

st.divider()

# =====================================
# Inputs
# =====================================

col1, col2 = st.columns(2)

with col1:

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    senior = st.selectbox(
        "Senior Citizen",
        [0, 1]
    )

    partner = st.selectbox(
        "Partner",
        ["No", "Yes"]
    )

    contract = st.selectbox(
        "Contract",
        [
            "Month-to-month",
            "One year",
            "Two year"
        ]
    )

    internet = st.selectbox(
        "Internet Service",
        [
            "DSL",
            "Fiber optic",
            "No"
        ]
    )

with col2:

    dependents = st.selectbox(
        "Dependents",
        ["No", "Yes"]
    )

    security = st.selectbox(
        "Online Security",
        ["No", "Yes"]
    )

    support = st.selectbox(
        "Tech Support",
        ["No", "Yes"]
    )

    paperless = st.selectbox(
        "Paperless Billing",
        ["No", "Yes"]
    )

    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Credit card",
            "Mailed check"
        ]
    )

tenure = st.number_input(
    "Tenure (Months)",
    min_value=0,
    max_value=100,
    value=12
)

monthly = st.number_input(
    "Monthly Charges",
    min_value=0.0,
    value=70.0
)

total = st.number_input(
    "Total Charges",
    min_value=0.0,
    value=1000.0
)

# =====================================
# Create Input Data
# =====================================

input_data = pd.DataFrame(
    0,
    index=[0],
    columns=features
)

# Numerical Features
input_data["SeniorCitizen"] = senior
input_data["tenure"] = tenure
input_data["MonthlyCharges"] = monthly
input_data["TotalCharges"] = total

# Gender
if "gender_Male" in input_data.columns:
    if gender == "Male":
        input_data["gender_Male"] = 1

# Partner
if "Partner_Yes" in input_data.columns:
    if partner == "Yes":
        input_data["Partner_Yes"] = 1

# Dependents
if "Dependents_Yes" in input_data.columns:
    if dependents == "Yes":
        input_data["Dependents_Yes"] = 1

# Contract
if contract == "One year":
    input_data["Contract_One year"] = 1

elif contract == "Two year":
    input_data["Contract_Two year"] = 1

# Internet Service
if internet == "Fiber optic":
    input_data["InternetService_Fiber optic"] = 1

elif internet == "No":
    input_data["InternetService_No"] = 1

# Online Security
if security == "Yes":
    input_data["OnlineSecurity_Yes"] = 1

# Tech Support
if support == "Yes":
    input_data["TechSupport_Yes"] = 1

# Paperless Billing
if paperless == "Yes":
    input_data["PaperlessBilling_Yes"] = 1

# Payment Method
if payment == "Electronic check":
    input_data["PaymentMethod_Electronic check"] = 1

elif payment == "Credit card":
    input_data["PaymentMethod_Credit card (automatic)"] = 1

elif payment == "Mailed check":
    input_data["PaymentMethod_Mailed check"] = 1

# =====================================
# Prediction
# =====================================

if st.button("Predict Churn"):

    scaled_data = scaler.transform(input_data)

    prediction = model.predict(scaled_data)[0]

    probability = model.predict_proba(
        scaled_data
    )[0][1]

    st.divider()

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ High Risk of Churn")
    else:
        st.success("✅ Customer Likely To Stay")

    st.write(
        f"### Churn Probability: {probability * 100:.2f}%"
    )

    st.progress(float(probability))

    st.metric(
        label="Risk Score",
        value=f"{probability * 100:.2f}%"
    )

    if probability < 0.30:
        st.success("Low Risk")

    elif probability < 0.60:
        st.warning("Medium Risk")

    else:
        st.error("High Risk")