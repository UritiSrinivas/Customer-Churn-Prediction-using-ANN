import streamlit as st
import pandas as pd
import numpy as np
import pickle
from tensorflow.keras.models import load_model

# --- Page Config ---
st.set_page_config(page_title="Churn Predictor", page_icon="🔮", layout="wide")

# --- Load Preprocessor and Model ---
@st.cache_resource
def load_model_and_preprocessor():
    try:
        with open("preprocessor.pkl", "rb") as f:
            preprocessor = pickle.load(f)
        model = load_model("churn_model.h5")
        return model, preprocessor
    except Exception as e:
        st.error(f"Error loading model or preprocessor: {e}")
        return None, None

model, preprocessor = load_model_and_preprocessor()

# --- Sidebar ---
with st.sidebar:
    st.title("🔮 Churn Predictor")
    st.markdown("Neural Network based customer churn prediction app.")
    st.markdown("---")
    st.info("Model: `model.h5`\nPreprocessor: `preprocessor.pkl`")

# --- UI Layout ---
st.title("Predict Customer Churn")
st.markdown("Fill out the customer details to predict churn probability.")

# --- Input Form ---
with st.form("input_form"):
    col1, col2 = st.columns(2)
    with col1:
        credit_score = st.number_input("Credit Score", 300, 850, 600)
        geography = st.selectbox("Geography", ["France", "Spain", "Germany"])
        gender = st.radio("Gender", ["Male", "Female"])
        age = st.slider("Age", 18, 100, 40)
        tenure = st.slider("Tenure", 0, 10, 3)
    with col2:
        balance = st.number_input("Balance", 0.0, 250000.0, 60000.0, step=1000.0)
        num_products = st.selectbox("Number of Products", [1, 2, 3, 4])
        has_card = st.radio("Has Credit Card?", ["Yes", "No"])
        is_active = st.radio("Is Active Member?", ["Yes", "No"])
        salary = st.number_input("Estimated Salary", 0.0, 300000.0, 50000.0, step=1000.0)

    submit = st.form_submit_button("Predict")

# --- Prediction Logic ---
if submit:
    if model is not None and preprocessor is not None:
        # Prepare input
        input_data = pd.DataFrame([{
            'CreditScore': credit_score,
            'Geography': geography,
            'Gender': gender,
            'Age': age,
            'Tenure': tenure,
            'Balance': balance,
            'NumOfProducts': num_products,
            'HasCrCard': 1 if has_card == 'Yes' else 0,
            'IsActiveMember': 1 if is_active == 'Yes' else 0,
            'EstimatedSalary': salary
        }])

        try:
            # Preprocess
            transformed_input = preprocessor.transform(input_data)

            # Predict
            probability = model.predict(transformed_input)[0][0]
            label = "Will Churn" if probability >= 0.5 else "Will Stay"
            color = "🔴" if probability >= 0.5 else "🟢"

            # Display
            st.subheader("🔎 Prediction Result")
            st.write(f"**Prediction:** {color} {label}")
            st.write(f"**Churn Probability:** `{probability:.2%}`")
            st.progress(float(probability))

        except Exception as e:
            st.error(f"Prediction failed: {e}")
    else:
        st.error("Model or preprocessor not loaded.")
