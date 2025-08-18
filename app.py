import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
st.set_page_config(page_title="Credit Card Fraud Detection", layout="centered")
# Paths
MODEL_PATH = "model/fraud_model.pkl"

# Load trained model
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error("❌ Model not found! Please run train_model.py first.")
        return None
    return joblib.load(MODEL_PATH)

model = load_model()

# ------------------- Streamlit UI -------------------
st.title("💳 Credit Card Fraud Detection App")

st.markdown("""
This app predicts whether a **credit card transaction** is **fraudulent or genuine**  
based on the features from the dataset.
""")

# Sidebar navigation
option = st.sidebar.radio("Choose an option:", ["Single Prediction", "Batch Prediction"])

# ------------------- Single Prediction -------------------
if option == "Single Prediction":
    st.subheader("🔮 Predict a Single Transaction")

    # Collect input values
    with st.form("fraud_form"):
        time = st.number_input("Transaction Time", min_value=0, value=1000)
        v_features = [st.number_input(f"V{i}", value=0.0) for i in range(1, 29)]
        amount = st.number_input("Transaction Amount", min_value=0.0, value=100.0)
        submitted = st.form_submit_button("Predict")

    if submitted and model:
        # Build input array
        input_data = np.array([ [time] + v_features + [amount] ])
        prediction = model.predict(input_data)[0]
        proba = model.predict_proba(input_data)[0][1]

        if prediction == 1:
            st.error(f"🚨 Fraudulent Transaction Detected! (Risk: {proba:.2%})")
        else:
            st.success(f"✅ Genuine Transaction (Fraud Risk: {proba:.2%})")

# ------------------- Batch Prediction -------------------
elif option == "Batch Prediction":
    st.subheader("📂 Upload CSV for Batch Fraud Detection")

    uploaded_file = st.file_uploader("Upload a CSV file with transactions", type=["csv"])

    if uploaded_file is not None and model:
        df = pd.read_csv(uploaded_file)

        st.write("📊 Uploaded Data Preview:")
        st.dataframe(df.head())

        if st.button("Run Prediction"):
            preds = model.predict(df)
            df["Fraud_Prediction"] = preds
            df["Fraud_Prediction"] = df["Fraud_Prediction"].map({0: "Genuine", 1: "Fraud"})

            st.success("✅ Predictions Completed")
            st.dataframe(df.head(20))

            # Download results
            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button("📥 Download Predictions", csv, "fraud_predictions.csv", "text/csv")
