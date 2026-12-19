import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "churn_model.pkl"
with open(MODEL_PATH, "rb") as f:
    art = pickle.load(f)

pipe, threshold = art["pipeline"], art["threshold"]
prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
names, train_mean, cat_features = art["names"], art["train_mean"], art["cat_features"]

st.title("Customer churn risk")

# ---------- Inputs ----------
c1, c2 = st.columns(2)
with c1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])
    tenure = st.slider("Tenure Months", 0, 72, 12)
    monthly = st.number_input("Monthly Charges ($)", 15.0, 125.0, 70.0)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check",
                                              "Bank transfer (automatic)", "Credit card (automatic)"])
with c2:
    phone = st.selectbox("Phone Service", ["Yes", "No"])
    internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
    yn = ["No", "Yes"]
    lines = st.selectbox("Multiple Lines", yn) if phone == "Yes" else "No phone service"
    if internet == "No":
        sec = backup = device = support = tv = movies = "No internet service"
    else:
        sec = st.selectbox("Online Security", yn)
        backup = st.selectbox("Online Backup", yn)
        device = st.selectbox("Device Protection", yn)
        support = st.selectbox("Tech Support", yn)
        tv = st.selectbox("Streaming TV", yn)
        movies = st.selectbox("Streaming Movies", yn)

# ---------- Build the row exactly like the training data ----------
row = {
    "Gender": gender, "Senior Citizen": senior, "Partner": partner, "Dependents": dependents,
    "Tenure Months": tenure, "Phone Service": phone, "Multiple Lines": lines,
    "Internet Service": internet, "Online Security": sec, "Online Backup": backup,
    "Device Protection": device, "Tech Support": support, "Streaming TV": tv,
    "Streaming Movies": movies, "Contract": contract, "Paperless Billing": paperless,
    "Payment Method": payment, "Monthly Charges": monthly,
    "Total Charges": monthly * tenure,   # estimate: not asked for, derived from tenure
}
service_vals = [phone, lines, sec, backup, device, support, tv, movies]
row["Num Services"] = sum(v == "Yes" for v in service_vals) + (internet != "No")
row["Avg Monthly Spend"] = row["Total Charges"] / max(tenure, 1)
row["Tenure Group"] = ("0-12" if tenure <= 12 else "13-24" if tenure <= 24
                       else "25-48" if tenure <= 48 else "49-72")
X_new = pd.DataFrame([row])

# ---------- Predict ----------
proba = pipe.predict_proba(X_new)[0, 1]

st.subheader(f"Churn probability: {proba:.0%}")
if proba >= threshold:
    st.error(f"Above the {threshold:.0%} action threshold: send a retention offer.")
else:
    st.success(f"Below the {threshold:.0%} action threshold: no offer needed.")

# ---------- Top reasons ----------
x = prep.transform(X_new)[0]
contrib = pd.Series(model.coef_[0] * (x - train_mean), index=names)

def original_feature(n):
    for c in cat_features:
        if n.startswith(c + "_"):
            return c
    return n

by_feature = contrib.groupby(original_feature).sum()
top = by_feature.reindex(by_feature.abs().sort_values(ascending=False).index[:6])

st.subheader("Top reasons")
st.caption("Positive = pushes churn risk up, negative = pushes it down (log-odds)")
st.bar_chart(top.sort_values())