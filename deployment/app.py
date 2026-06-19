"""Streamlit frontend for Tourism Package Prediction."""

import os
import pickle

import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download

HF_USERNAME = os.environ.get("HF_USERNAME", "nehruji")
MODEL_REPO = f"{HF_USERNAME}/tourism-package-model"
LOCAL_MODEL_PATH = os.path.join(os.path.dirname(__file__), "best_model.pkl")


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    """Load model from local file (Docker build) or Hugging Face Hub fallback."""
    if os.path.exists(LOCAL_MODEL_PATH):
        with open(LOCAL_MODEL_PATH, "rb") as f:
            return pickle.load(f)

    token = os.environ.get("HF_TOKEN")
    model_path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename="best_model.pkl",
        repo_type="model",
        token=token,
    )
    with open(model_path, "rb") as f:
        return pickle.load(f)


st.set_page_config(page_title="Tourism Package Prediction", page_icon="✈️")
st.title("✈️ Wellness Tourism Package Prediction")
st.markdown(
    "Predict whether a customer will purchase the Wellness Tourism Package."
)

try:
    model = load_model()
except Exception as exc:
    st.error(f"Failed to load model: {exc}")
    st.stop()

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", 18, 100, 35)
        typeof_contact = st.selectbox(
            "Type of Contact", ["Self Enquiry", "Company Invited"]
        )
        city_tier = st.selectbox("City Tier", [1, 2, 3])
        duration_of_pitch = st.number_input(
            "Duration of Pitch", 1.0, 60.0, 10.0
        )
        occupation = st.selectbox(
            "Occupation",
            ["Salaried", "Freelancer", "Small Business", "Large Business"],
        )
        gender = st.selectbox("Gender", ["Male", "Female"])
        number_of_person_visiting = st.selectbox(
            "Persons Visiting", [1, 2, 3, 4, 5]
        )
        number_of_followups = st.number_input("Follow-ups", 1.0, 10.0, 3.0)
        product_pitched = st.selectbox(
            "Product Pitched",
            ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"],
        )
    with col2:
        preferred_property_star = st.selectbox(
            "Property Star", [1.0, 2.0, 3.0, 4.0, 5.0]
        )
        marital_status = st.selectbox(
            "Marital Status", ["Single", "Married", "Divorced"]
        )
        number_of_trips = st.number_input("Annual Trips", 0.0, 20.0, 2.0)
        passport = st.selectbox("Passport", [0, 1])
        pitch_satisfaction_score = st.selectbox(
            "Pitch Satisfaction", [1, 2, 3, 4, 5]
        )
        own_car = st.selectbox("Own Car", [0, 1])
        number_of_children_visiting = st.selectbox(
            "Children Visiting", [0.0, 1.0, 2.0, 3.0]
        )
        designation = st.selectbox(
            "Designation",
            ["Executive", "Manager", "Senior Manager", "AVP", "VP"],
        )
        monthly_income = st.number_input(
            "Monthly Income", 5000.0, 100000.0, 20000.0
        )
    submitted = st.form_submit_button("Predict")

if submitted:
    input_data = pd.DataFrame(
        [
            {
                "Age": age,
                "TypeofContact": typeof_contact,
                "CityTier": city_tier,
                "DurationOfPitch": duration_of_pitch,
                "Occupation": occupation,
                "Gender": gender,
                "NumberOfPersonVisiting": number_of_person_visiting,
                "NumberOfFollowups": number_of_followups,
                "ProductPitched": product_pitched,
                "PreferredPropertyStar": preferred_property_star,
                "MaritalStatus": marital_status,
                "NumberOfTrips": number_of_trips,
                "Passport": passport,
                "PitchSatisfactionScore": pitch_satisfaction_score,
                "OwnCar": own_car,
                "NumberOfChildrenVisiting": number_of_children_visiting,
                "Designation": designation,
                "MonthlyIncome": monthly_income,
            }
        ]
    )
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]
    if prediction == 1:
        st.success(
            f"Likely to purchase (Probability: {probability:.2%})"
        )
    else:
        st.warning(
            f"Unlikely to purchase (Probability: {probability:.2%})"
        )
