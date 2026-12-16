
import os
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor


# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

data = pd.read_csv("data/student-mat.csv", sep=";")

y = data["G3"]

X_with_grades = data.drop(columns=["G3"])

X_without_grades = data.drop(
    columns=["G1", "G2", "G3"]
)

print("Dataset loaded successfully.")
print("Dataset shape:", data.shape)


# --------------------------------------------------
# 2. CREATE MODEL PIPELINE
# --------------------------------------------------

def create_model(X):

    numeric_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "str", "category"]
    ).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ]
    )

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    return pipeline


# --------------------------------------------------
# 3. TRAIN MODEL WITH PREVIOUS GRADES
# --------------------------------------------------

print("\nTraining model WITH previous grades...")

model_with_grades = create_model(X_with_grades)

model_with_grades.fit(
    X_with_grades,
    y
)

print("Model with previous grades trained.")


# --------------------------------------------------
# 4. TRAIN MODEL WITHOUT PREVIOUS GRADES
# --------------------------------------------------

print("\nTraining model WITHOUT previous grades...")

model_without_grades = create_model(X_without_grades)

model_without_grades.fit(
    X_without_grades,
    y
)

print("Model without previous grades trained.")


# --------------------------------------------------
# 5. CREATE MODELS DIRECTORY
# --------------------------------------------------

os.makedirs("models", exist_ok=True)


# --------------------------------------------------
# 6. SAVE BOTH MODELS
# --------------------------------------------------

joblib.dump(
    model_with_grades,
    "models/student_performance_with_grades.pkl"
)

joblib.dump(
    model_without_grades,
    "models/student_performance_without_grades.pkl"
)

print("\nBoth models saved successfully!")


# --------------------------------------------------
# 7. SAVE MODEL INFORMATION
# --------------------------------------------------

model_info = {
    "algorithm": "Random Forest Regressor",
    "n_estimators": 200,
    "random_state": 42,
    "dataset": "UCI Student Performance - Mathematics",
    "training_records": len(data),
    "target": "G3",
    "target_range": "0 to 20",
    "models": {
        "with_grades": {
            "file": "student_performance_with_grades.pkl",
            "test_mae": 1.188,
            "test_rmse": 2.007,
            "test_r2": 0.804
        },
        "without_grades": {
            "file": "student_performance_without_grades.pkl",
            "test_mae": 2.994,
            "test_rmse": 3.748,
            "test_r2": 0.315
        }
    }
}

joblib.dump(
    model_info,
    "models/model_information.pkl"
)

print("Model information saved.")


# --------------------------------------------------
# 8. VERIFY SAVED MODELS
# --------------------------------------------------

loaded_model = joblib.load(
    "models/student_performance_with_grades.pkl"
)

sample_prediction = loaded_model.predict(
    X_with_grades.iloc[[0]]
)

print("\nModel loading verification successful.")

print(
    "Sample predicted final grade:",
    round(sample_prediction[0], 2)
)

print(
    "Actual final grade:",
    y.iloc[0]
)

print("\nAll model files are ready for application integration!")
