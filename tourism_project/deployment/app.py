"""Streamlit app: predict whether a customer will purchase the Wellness Tourism Package."""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "tourism_model.joblib"
METRICS_PATH = APP_DIR / "model_metrics.json"

st.set_page_config(page_title="Wellness Tourism Package Prediction", page_icon="🧳", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("🧳 Wellness Tourism Package Prediction")
st.write(
    "Enter the customer details below to estimate the likelihood that the customer "
    "will purchase the **Wellness Tourism Package** before the sales team makes contact."
)

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run the GitHub Actions pipeline so it commits the model to this folder.")
    st.stop()

model = load_model()

with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Decision threshold", 0.05, 0.95, 0.50, 0.05,
                          help="Customers with a purchase probability at or above this value are flagged as likely buyers.")
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text())
        st.header("Model performance (test set)")
        st.metric("F1 score", f"{metrics['test_f1']:.3f}")
        st.metric("Recall", f"{metrics['test_recall']:.3f}")
        st.metric("Precision", f"{metrics['test_precision']:.3f}")
        st.metric("ROC AUC", f"{metrics['test_roc_auc']:.3f}")

st.subheader("Customer details")
col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", 18, 100, 36)
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox("Marital status", ["Single", "Married", "Divorced"])
    occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
    monthly_income = st.number_input("Monthly income", 1000, 200000, 22500, step=500)

with col2:
    city_tier = st.selectbox("City tier", [1, 2, 3], help="Tier 1 is the most developed.")
    type_of_contact = st.selectbox("Type of contact", ["Self Enquiry", "Company Invited"])
    number_of_persons = st.number_input("Number of persons visiting", 1, 10, 3)
    number_of_children = st.number_input("Children visiting (below age 5)", 0, 5, 1)
    preferred_star = st.selectbox("Preferred property star rating", [3, 4, 5])
    number_of_trips = st.number_input("Average trips per year", 1, 30, 3)

with col3:
    passport = st.selectbox("Holds a valid passport?", ["No", "Yes"])
    own_car = st.selectbox("Owns a car?", ["No", "Yes"], index=1)
    product_pitched = st.selectbox("Product pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
    duration_of_pitch = st.number_input("Duration of pitch (minutes)", 1, 150, 14)
    number_of_followups = st.number_input("Number of follow-ups", 1, 10, 4)
    pitch_satisfaction = st.slider("Pitch satisfaction score", 1, 5, 3)

# Column names and order must match the training data
input_df = pd.DataFrame([{
    "Age": age,
    "TypeofContact": type_of_contact,
    "CityTier": city_tier,
    "DurationOfPitch": duration_of_pitch,
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": number_of_persons,
    "NumberOfFollowups": number_of_followups,
    "ProductPitched": product_pitched,
    "PreferredPropertyStar": preferred_star,
    "MaritalStatus": marital_status,
    "NumberOfTrips": number_of_trips,
    "Passport": 1 if passport == "Yes" else 0,
    "PitchSatisfactionScore": pitch_satisfaction,
    "OwnCar": 1 if own_car == "Yes" else 0,
    "NumberOfChildrenVisiting": number_of_children,
    "Designation": designation,
    "MonthlyIncome": monthly_income,
}])

with st.expander("Input data sent to the model"):
    st.dataframe(input_df)

if st.button("Predict", type="primary"):
    probability = float(model.predict_proba(input_df)[0, 1])
    will_buy = probability >= threshold
    st.progress(min(max(probability, 0.0), 1.0))
    st.metric("Purchase probability", f"{probability:.1%}")
    if will_buy:
        st.success("✅ Likely to purchase the Wellness Tourism Package - prioritise this customer.")
    else:
        st.warning("⚠️ Unlikely to purchase the Wellness Tourism Package at the selected threshold.")
