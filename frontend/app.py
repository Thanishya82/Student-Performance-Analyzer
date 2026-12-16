
import streamlit as st
import requests

# Page configuration
st.set_page_config(
    page_title="EduPulse",
    page_icon="🎓",
    layout="wide"
)

# API URL
API_URL = "http://127.0.0.1:8000/predict"

# Page title
st.title("🎓 EduPulse")
st.subheader("Student Academic Risk & Improvement Analyzer")

st.write(
    "Enter student information to predict the expected final grade. "
    "EduPulse uses machine learning to analyze academic performance."
)

st.divider()

# Student information
st.header("1. Student Information")

col1, col2, col3 = st.columns(3)

with col1:
    school = st.selectbox("School", ["GP", "MS"])
    sex = st.selectbox("Sex", ["F", "M"])
    age = st.number_input("Age", min_value=15, max_value=22, value=17)

with col2:
    address = st.selectbox("Address", ["U", "R"])
    famsize = st.selectbox("Family Size", ["GT3", "LE3"])
    Pstatus = st.selectbox("Parent Status", ["T", "A"])

with col3:
    Medu = st.selectbox("Mother's Education", [0, 1, 2, 3, 4])
    Fedu = st.selectbox("Father's Education", [0, 1, 2, 3, 4])
    guardian = st.selectbox("Guardian", ["mother", "father", "other"])

st.divider()

# Academic information
st.header("2. Academic Information")

col1, col2, col3 = st.columns(3)

with col1:
    traveltime = st.selectbox("Travel Time", [1, 2, 3, 4])
    studytime = st.selectbox("Weekly Study Time", [1, 2, 3, 4])

with col2:
    failures = st.selectbox("Previous Failures", [0, 1, 2, 3])
    absences = st.number_input(
        "Number of Absences",
        min_value=0,
        max_value=93,
        value=0
    )

with col3:
    reason = st.selectbox(
        "Reason for Choosing School",
        ["home", "reputation", "course", "other"]
    )

st.divider()

# Family and lifestyle information
st.header("3. Family and Lifestyle Information")

col1, col2, col3 = st.columns(3)

with col1:
    Mjob = st.selectbox(
        "Mother's Job",
        ["teacher", "health", "services", "at_home", "other"]
    )
    Fjob = st.selectbox(
        "Father's Job",
        ["teacher", "health", "services", "at_home", "other"]
    )
    famrel = st.selectbox("Family Relationship Quality", [1, 2, 3, 4, 5])

with col2:
    freetime = st.selectbox("Free Time", [1, 2, 3, 4, 5])
    goout = st.selectbox("Going Out", [1, 2, 3, 4, 5])
    health = st.selectbox("Health Status", [1, 2, 3, 4, 5])

with col3:
    Dalc = st.selectbox("Workday Alcohol Consumption", [1, 2, 3, 4, 5])
    Walc = st.selectbox("Weekend Alcohol Consumption", [1, 2, 3, 4, 5])
    romantic = st.selectbox("In a Romantic Relationship?", ["yes", "no"])

st.divider()

# Support and activities
st.header("4. Support and Activities")

col1, col2 = st.columns(2)

with col1:
    schoolsup = st.selectbox("Extra Educational Support", ["yes", "no"])
    famsup = st.selectbox("Family Educational Support", ["yes", "no"])
    paid = st.selectbox("Extra Paid Classes", ["yes", "no"])
    activities = st.selectbox("Extra-curricular Activities", ["yes", "no"])

with col2:
    nursery = st.selectbox("Attended Nursery School", ["yes", "no"])
    higher = st.selectbox("Wants Higher Education", ["yes", "no"])
    internet = st.selectbox("Internet Access at Home", ["yes", "no"])

st.divider()

# Previous grades
st.header("5. Previous Grades")

use_previous_grades = st.checkbox(
    "I have the student's previous grades (G1 and G2)"
)

G1 = None
G2 = None

if use_previous_grades:
    col1, col2 = st.columns(2)

    with col1:
        G1 = st.number_input(
            "First Period Grade (G1)",
            min_value=0,
            max_value=20,
            value=10
        )

    with col2:
        G2 = st.number_input(
            "Second Period Grade (G2)",
            min_value=0,
            max_value=20,
            value=10
        )

st.divider()

# Prediction
if st.button("Predict Final Grade", type="primary", use_container_width=True):

    student_data = {
        "school": school,
        "sex": sex,
        "age": age,
        "address": address,
        "famsize": famsize,
        "Pstatus": Pstatus,
        "Medu": Medu,
        "Fedu": Fedu,
        "Mjob": Mjob,
        "Fjob": Fjob,
        "reason": reason,
        "guardian": guardian,
        "traveltime": traveltime,
        "studytime": studytime,
        "failures": failures,
        "schoolsup": schoolsup,
        "famsup": famsup,
        "paid": paid,
        "activities": activities,
        "nursery": nursery,
        "higher": higher,
        "internet": internet,
        "romantic": romantic,
        "famrel": famrel,
        "freetime": freetime,
        "goout": goout,
        "Dalc": Dalc,
        "Walc": Walc,
        "health": health,
        "absences": absences
    }

    if use_previous_grades:
        student_data["G1"] = G1
        student_data["G2"] = G2

    try:
        response = requests.post(
            API_URL,
            json={"student_data": student_data},
            timeout=10
        )

        if response.status_code == 200:
            result = response.json()

            st.success("Prediction completed successfully!")

            st.metric(
                "Predicted Final Grade",
                f"{result['predicted_final_grade']:.2f} / 20"
            )

            st.write("Model used:", result["model_used"])

            st.info(
                "This is a machine learning estimate, not a guaranteed final grade."
            )

        else:
            st.error(f"API Error: {response.json().get('detail', 'Unknown error')}")

    except requests.exceptions.ConnectionError:
        st.error(
            "Could not connect to the backend. "
            "Please make sure the FastAPI server is running."
        )

    except requests.exceptions.RequestException as error:
        st.error(f"Request failed: {error}")
