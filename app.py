# app.py
import streamlit as st
import joblib
import numpy as np

# ----------------------------------------
# Load Saved Model
# ----------------------------------------
model = joblib.load('insurance_model.pkl')

# ----------------------------------------
# Streamlit App UI
# ----------------------------------------
st.set_page_config(page_title="Insurance Predictor", page_icon="🧾", layout="centered")
st.title("🧾 Insurance Purchase Prediction App")
st.write("Predict whether a person will buy insurance based on Age and Income.")

# ----------------------------------------
# User Inputs
# ----------------------------------------
age = st.number_input("Enter Age", min_value=10, max_value=100, value=25, step=1)
income = st.number_input("Enter Income", min_value=1000, max_value=20000, value=5000, step=500)

# ----------------------------------------
# Prediction
# ----------------------------------------
if st.button("Predict"):
    input_data = np.array([[age, income]])
    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.success("✅ This person is **likely to buy insurance.**")
    else:
        st.error("❌ This person is **unlikely to buy insurance.**")

# ----------------------------------------
# Footer
# ----------------------------------------
st.markdown("""
---
### 🧠 About
Built using **Logistic Regression** and **Streamlit**  
**Developed by:** Bishnu Kumar Baniya
Model File: `insurance_model.pkl`
""")
