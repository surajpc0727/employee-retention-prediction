
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Employee Retention Prediction",
    page_icon="📊",
    layout="centered"
)

model = joblib.load("best_employee_model_compressed.pkl")

st.title("Employee Retention Prediction")

st.write(
    "This application estimates whether a person may be looking "
    "for a job change based on the provided information."
)

st.info(
    "This is a prediction of job-change intention, not proof "
    "that an employee will resign."
)

st.subheader("Enter Employee Information")

with st.form("employee_form"):

    city = st.text_input("City Code", value="city_103")

    city_development_index = st.number_input(
        "City Development Index",
        min_value=0.0,
        max_value=1.0,
        value=0.92
    )

    relevent_experience = st.selectbox(
        "Relevant Experience",
        ["Has relevent experience", "No relevent experience"]
    )

    enrolled_university = st.selectbox(
        "Enrolled University",
        ["no_enrollment", "Part time course", "Full time course"]
    )

    education_level = st.selectbox(
        "Education Level",
        ["Graduate", "Masters", "High School", "Phd", "Primary School"]
    )

    major_discipline = st.selectbox(
        "Major Discipline",
        ["STEM", "Humanities", "Business Degree", "Arts",
         "No Major", "Other"]
    )

    experience = st.selectbox(
        "Experience",
        ["1", "2", "3", "4", "5", "6", "7", "8", "9",
         "10", "11", "12", "13", "14", "15", "16",
         "17", "18", "19", "20", ">20", "<1"]
    )

    company_size = st.selectbox(
        "Company Size",
        ["50-99", "100-500", "1000-4999", "10-49",
         "10000+", "500-999", "5000-9999", "<10"]
    )

    company_type = st.selectbox(
        "Company Type",
        ["Pvt Ltd", "Funded Startup", "Public Sector",
         "Early Stage Startup", "NGO", "Other"]
    )

    last_new_job = st.selectbox(
        "Last New Job",
        ["never", "1", "2", "3", "4", ">4"]
    )

    training_hours = st.number_input(
        "Training Hours",
        min_value=0,
        max_value=500,
        value=50
    )

    submit = st.form_submit_button("Predict")

if submit:

    input_data = pd.DataFrame([{
        "city": city,
        "city_development_index": city_development_index,
        "relevent_experience": relevent_experience,
        "enrolled_university": enrolled_university,
        "education_level": education_level,
        "major_discipline": major_discipline,
        "experience": experience,
        "company_size": company_size,
        "company_type": company_type,
        "last_new_job": last_new_job,
        "training_hours": training_hours
    }])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")

    st.write(
        f"Estimated probability of looking for a job change: "
        f"{probability:.2%}"
    )

    if prediction == 1:
        st.warning("The model predicts job-change intention.")
    else:
        st.success("The model predicts no job-change intention.")

    st.caption(
        "This model is for educational demonstration only. "
        "It should not be used to make employment decisions."
    )
