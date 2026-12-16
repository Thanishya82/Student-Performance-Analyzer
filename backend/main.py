
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"


# --------------------------------------------------
# 2. LOAD SAVED ML MODELS
# --------------------------------------------------

try:
    model_with_grades = joblib.load(
        MODEL_DIR / "student_performance_with_grades.pkl"
    )

    model_without_grades = joblib.load(
        MODEL_DIR / "student_performance_without_grades.pkl"
    )

    print("Both ML models loaded successfully!")

except FileNotFoundError as error:
    raise RuntimeError(
        f"Saved model file not found: {error}"
    ) from error


# --------------------------------------------------
# 3. CREATE FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="EduPulse API",
    description="Student Academic Performance Prediction API",
    version="1.0.0"
)


# --------------------------------------------------
# 4. REQUEST FORMAT
# --------------------------------------------------

class PredictionRequest(BaseModel):
    student_data: dict[str, Any]


# --------------------------------------------------
# 5. VALIDATION RULES
# --------------------------------------------------

VALID_CATEGORIES = {
    "school": ["GP", "MS"],
    "sex": ["F", "M"],
    "address": ["U", "R"],
    "famsize": ["LE3", "GT3"],
    "Pstatus": ["T", "A"],
    "Mjob": [
        "teacher", "health", "services",
        "at_home", "other"
    ],
    "Fjob": [
        "teacher", "health", "services",
        "at_home", "other"
    ],
    "reason": ["home", "reputation", "course", "other"],
    "guardian": ["mother", "father", "other"],
    "schoolsup": ["yes", "no"],
    "famsup": ["yes", "no"],
    "paid": ["yes", "no"],
    "activities": ["yes", "no"],
    "nursery": ["yes", "no"],
    "higher": ["yes", "no"],
    "internet": ["yes", "no"],
    "romantic": ["yes", "no"]
}

NUMERIC_RANGES = {
    "age": (15, 22),
    "Medu": (0, 4),
    "Fedu": (0, 4),
    "traveltime": (1, 4),
    "studytime": (1, 4),
    "failures": (0, 3),
    "famrel": (1, 5),
    "freetime": (1, 5),
    "goout": (1, 5),
    "Dalc": (1, 5),
    "Walc": (1, 5),
    "health": (1, 5),
    "absences": (0, 93),
    "G1": (0, 20),
    "G2": (0, 20)
}


# --------------------------------------------------
# 6. ROOT ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Welcome to EduPulse API!",
        "status": "Running"
    }


# --------------------------------------------------
# 7. HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "models_loaded": True
    }


# --------------------------------------------------
# 8. PREDICTION ENDPOINT
# --------------------------------------------------

@app.post("/predict")
def predict_student_performance(request: PredictionRequest):

    student_data = request.student_data

    # Check which previous grades are provided
    has_g1 = "G1" in student_data
    has_g2 = "G2" in student_data

    if has_g1 != has_g2:
        raise HTTPException(
            status_code=400,
            detail="Please provide both G1 and G2, or omit both."
        )

    # Select the appropriate model
    if has_g1 and has_g2:
        selected_model = model_with_grades
        model_type = "With Previous Grades"

    else:
        selected_model = model_without_grades
        model_type = "Without Previous Grades"

    expected_columns = selected_model.feature_names_in_.tolist()

    # Check for missing fields
    missing_fields = [
        column
        for column in expected_columns
        if column not in student_data
    ]

    # Check for empty strings, spaces and null values
    empty_fields = [
        column
        for column in expected_columns
        if column in student_data
        and (
            student_data[column] is None
            or (
                isinstance(student_data[column], str)
                and not student_data[column].strip()
            )
        )
    ]

    # Display all missing and empty fields together
    invalid_required_fields = sorted(
        set(missing_fields + empty_fields)
    )

    if invalid_required_fields:

        raise HTTPException(
            status_code=400,
            detail=(
                "Please enter valid values for the following "
                "required student details: "
                + ", ".join(invalid_required_fields)
                + "."
            )
        )

    # Validate categorical values
    invalid_categories = []

    for field, allowed_values in VALID_CATEGORIES.items():

        if field in student_data:

            value = student_data[field]

            if not isinstance(value, str) or value not in allowed_values:

                invalid_categories.append(
                    f"{field} (allowed: {', '.join(allowed_values)})"
                )

    if invalid_categories:

        raise HTTPException(
            status_code=400,
            detail=(
                "Invalid categorical values: "
                + "; ".join(invalid_categories)
            )
        )

    # Validate numeric values and ranges
    invalid_numeric_fields = []

    for field, (minimum, maximum) in NUMERIC_RANGES.items():

        if field in student_data:

            value = student_data[field]

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not minimum <= value <= maximum
            ):

                invalid_numeric_fields.append(
                    f"{field} (allowed range: {minimum}-{maximum})"
                )

    if invalid_numeric_fields:

        raise HTTPException(
            status_code=400,
            detail=(
                "Invalid numeric values: "
                + "; ".join(invalid_numeric_fields)
            )
        )

    # Arrange input in the correct column order
    input_data = {
        column: student_data[column]
        for column in expected_columns
    }

    input_df = pd.DataFrame([input_data])

    # Generate prediction
    try:

        predicted_grade = selected_model.predict(input_df)[0]

    except (ValueError, TypeError) as error:

        raise HTTPException(
            status_code=400,
            detail=f"Invalid student input: {error}"
        ) from error

    # Return prediction result
    return {
        "project": "EduPulse",
        "model_used": model_type,
        "predicted_final_grade": round(float(predicted_grade), 2),
        "grade_scale": "0 to 20"
    }
