import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# Page Configuration
st.set_page_config(
    page_title="Fraud Detection System",
    layout="wide"
)

# Title
st.title("💳 Fraud Detection System")
st.markdown("Upload a transaction CSV file to detect fraudulent transactions.")

# Load Model
model = joblib.load("fraud_model.pkl")

# File Upload
uploaded_file = st.file_uploader(
    "Upload Transaction CSV",
    type=["csv"]
)

if uploaded_file is not None:

    # Read CSV
    data = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Data")
    st.dataframe(data.head())

    # Remove Class column if present
    if "Class" in data.columns:
        data_for_prediction = data.drop("Class", axis=1)
    else:
        data_for_prediction = data.copy()

    # Generate Predictions
    predictions = model.predict(data_for_prediction)

    # Convert Predictions
    prediction_labels = [
        "Fraud" if p == -1 else "Legitimate"
        for p in predictions
    ]

    # Add Prediction Column
    result_df = data.copy()
    result_df["Prediction"] = prediction_labels

    # Metrics
    fraud_count = result_df[
        result_df["Prediction"] == "Fraud"
    ].shape[0]

    legit_count = result_df[
        result_df["Prediction"] == "Legitimate"
    ].shape[0]

    total_transactions = len(result_df)

    fraud_percentage = (
        fraud_count / total_transactions
    ) * 100

    # Dashboard Metrics
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Transactions",
        total_transactions
    )

    col2.metric(
        "Fraud Transactions",
        fraud_count
    )

    col3.metric(
        "Fraud Percentage",
        f"{fraud_percentage:.2f}%"
    )

    # Pie Chart
    st.subheader("📊 Fraud vs Legitimate Transactions")

    pie_data = pd.DataFrame({
        "Category": ["Fraud", "Legitimate"],
        "Count": [fraud_count, legit_count]
    })

    fig = px.pie(
        pie_data,
        names="Category",
        values="Count",
        title="Fraud vs Legitimate Transactions"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Fraud Transactions Only
    st.subheader("🚨 Fraud Transactions Only")

    fraud_df = result_df[
        result_df["Prediction"] == "Fraud"
    ]

    st.dataframe(fraud_df)

    # All Results
    st.subheader("📋 All Prediction Results")
    st.dataframe(result_df)

    # Download Button
    csv = result_df.to_csv(index=False)

    st.download_button(
        label="📥 Download Results",
        data=csv,
        file_name="fraud_predictions.csv",
        mime="text/csv"
    )

else:
    st.info("Please upload a CSV file to start fraud detection.")