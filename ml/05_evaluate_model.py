
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ---------------------------------------
# 1. LOAD DATASET
# ---------------------------------------

data = pd.read_csv("data/student-mat.csv", sep=";")

print("\n--- DATASET INFORMATION ---")
print("Dataset shape:", data.shape)


# ---------------------------------------
# 2. CREATE FEATURE SETS
# ---------------------------------------

y = data["G3"]

# Experiment 1: Include G1 and G2
X_with_grades = data.drop(columns=["G3"])

# Experiment 2: Exclude G1 and G2
X_without_grades = data.drop(
    columns=["G1", "G2", "G3"]
)

feature_sets = {
    "With Previous Grades": X_with_grades,
    "Without Previous Grades": X_without_grades
}


# ---------------------------------------
# 3. SAME TRAIN-TEST SPLIT
# ---------------------------------------

indices = np.arange(len(data))

train_indices, test_indices = train_test_split(
    indices,
    test_size=0.2,
    random_state=42
)

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]

print("\n--- DATA SPLIT ---")
print("Training records:", len(train_indices))
print("Testing records:", len(test_indices))


# ---------------------------------------
# 4. MODEL EVALUATION FUNCTION
# ---------------------------------------

all_metrics = []


def evaluate_model(X, feature_set_name):

    print("\n" + "=" * 45)
    print(feature_set_name)
    print("=" * 45)

    X_train = X.iloc[train_indices]
    X_test = X.iloc[test_indices]

    # Identify numerical and categorical columns
    numerical_columns = X.select_dtypes(
        include=["int64", "float64"]
    ).columns

    categorical_columns = X.select_dtypes(
    include=["object", "str", "category"]
).columns

    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numerical_columns),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_columns
            )
        ]
    )

    # Random Forest pipeline
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=200,
                    random_state=42
                )
            )
        ]
    )

    # Train and predict
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    # Evaluation metrics
    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    print("\nEvaluation Results:")
    print(f"MAE:  {mae:.3f}")
    print(f"RMSE: {rmse:.3f}")
    print(f"R2 Score: {r2:.3f}")

    # Save metrics
    all_metrics.append({
        "Feature Set": feature_set_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    # Create prediction records
    results = pd.DataFrame({
        "Actual Grade": y_test.to_numpy(),
        "Predicted Grade": predictions
    })

    results["Error"] = (
        results["Actual Grade"] -
        results["Predicted Grade"]
    )

    results["Absolute Error"] = results["Error"].abs()

    # Save prediction results
    filename = (
        "data/predictions_with_grades.csv"
        if feature_set_name == "With Previous Grades"
        else "data/predictions_without_grades.csv"
    )

    results.to_csv(filename, index=False)

    print("\nPrediction results saved to:", filename)

    # ---------------------------------------
    # 5. ACTUAL VS PREDICTED GRAPH
    # ---------------------------------------

    chart = px.scatter(
        results,
        x="Actual Grade",
        y="Predicted Grade",
        title=f"Actual vs Predicted Grades - {feature_set_name}",
        labels={
            "Actual Grade": "Actual Final Grade",
            "Predicted Grade": "Predicted Final Grade"
        },
        hover_data=["Error", "Absolute Error"]
    )

    # Ideal prediction reference line
    chart.add_shape(
        type="line",
        x0=0,
        y0=0,
        x1=20,
        y1=20,
        line=dict(dash="dash")
    )

    chart.update_layout(
        template="plotly_white",
        height=550
    )

    chart.write_html(
        filename.replace(".csv", "_actual_vs_predicted.html")
    )

    chart.show()

    # ---------------------------------------
    # 6. RESIDUAL ANALYSIS
    # ---------------------------------------

    residual_chart = px.scatter(
        results,
        x="Actual Grade",
        y="Error",
        title=f"Prediction Error Analysis - {feature_set_name}",
        labels={
            "Actual Grade": "Actual Final Grade",
            "Error": "Prediction Error (Actual - Predicted)"
        },
        hover_data=["Predicted Grade", "Absolute Error"]
    )

    residual_chart.add_hline(
        y=0,
        line_dash="dash"
    )

    residual_chart.update_layout(
        template="plotly_white",
        height=550
    )

    residual_chart.write_html(
        filename.replace(".csv", "_residuals.html")
    )

    residual_chart.show()


# ---------------------------------------
# 7. RUN BOTH EXPERIMENTS
# ---------------------------------------

for name, features in feature_sets.items():
    evaluate_model(features, name)


# ---------------------------------------
# 8. SAVE FINAL METRICS
# ---------------------------------------

metrics_df = pd.DataFrame(all_metrics)

print("\n\n--- FINAL MODEL EVALUATION ---")
print(metrics_df.round(3).to_string(index=False))

metrics_df.to_csv(
    "data/model_evaluation_results.csv",
    index=False
)

print("\nModel evaluation completed successfully!")
