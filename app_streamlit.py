import streamlit as st
import pandas as pd
import numpy as np
import joblib

model = joblib.load('bestRF_customerchurn.joblib')

st.set_page_config(page_title="Customer Churn Classifier", page_icon="💡")
st.title("💡 Customer Churn Prediction (Random Forest)")
st.write("Aplikasi ini memprediksi apakah pelanggan akan berhenti berlangganan (churn) atau tidak berdasarkan data mereka.")

st.subheader("Masukkan Data Pelanggan")

age = st.number_input("Umur", min_value=18, max_value=100, value=30)
income = st.number_input("Pendapatan (Income)", min_value=0, value=50000)
tenure = st.number_input("Lama Berlangganan (bulan)", min_value=1, max_value=72, value=12)
monthly_charge = st.number_input("Tagihan Bulanan (Monthly Charge)", min_value=0, value=70)
total_charge = st.number_input("Total Tagihan (Total Charge)", min_value=0, value=8000)

gender = st.selectbox("Jenis Kelamin", ['Male', 'Female'])
region = st.selectbox("Wilayah", ['North', 'South', 'East', 'West'])
contract_type = st.selectbox("Jenis Kontrak", ['Month-to-Month', 'One year', 'Two year'])
internet_service = st.selectbox("Layanan Internet", ['DSL', 'Fiber optic', 'No'])

data = pd.DataFrame({
    'Age': [age],
    'Gender': [gender],
    'Region': [region],
    'ContractType': [contract_type],
    'InternetService': [internet_service],
    'MonthlyCharge': [monthly_charge],
    'TotalCharge': [total_charge],
    'Income': [income],
    'Tenure': [tenure]
})

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
for col in ['Gender', 'Region', 'ContractType', 'InternetService']:
    data[col] = le.fit_transform(data[col])

if st.button("Prediksi"):
    prediction = model.predict(data)[0]
    proba = model.predict_proba(data)[0][1] * 100

    if prediction == 'Yes' or prediction == 1:
        st.error(f"🚨 Pelanggan kemungkinan akan CHURN ({proba:.2f}%)")
    else:
        st.success(f"✅ Pelanggan kemungkinan TIDAK CHURN ({100 - proba:.2f}%)")

st.markdown("---")
st.caption("Dibuat untuk latihan seleksi LKS - Machine Learning | Model: Random Forest | By: Nadya 💙")
