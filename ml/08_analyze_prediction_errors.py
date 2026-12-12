
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import train_test_split


# -----------------------------------------
# 1. LOAD ORIGINAL DATASET
# -----------------------------------------

data = pd.read_csv("data/student-mat.csv", sep=";")

print("\n--- DATASET LOADED ---")
print("Dataset shape:", data.shape)


# -----------------------------------------
# 2. RECREATE THE ORIGINAL TEST SPLIT
# -----------------------------------------

indices = np.arange(len(data))

train_indices, test_indices = train_test_split(
    indices,
    test_size=0.2,
    random_state=42
)

# Recover the original test records
test_data = data.iloc[test_indices].copy()
test_data = test_data.reset_index(drop=True)

print("Test records:", len(test_data))


# -----------------------------------------
# 3. ANALYSE PREDICTION ERRORS
# -----------------------------------------

def analyse_errors(prediction_file, feature_set_name, output_file):

    print("\n" + "=" * 55)
    print(feature_set_name)
    print("=" * 55)

    # Load existing predictions
    predictions = pd.read_csv(prediction_file)

    # Verify that prediction order matches test records
    if len(predictions) != len(test_data):
        raise ValueError(
            "Prediction count does not match test dataset size."
        )

    # Combine original test features with predictions
    results = pd.concat(
        [
            test_data.reset_index(drop=True),
            predictions.reset_index(drop=True)
        ],
        axis=1
    )

    # Calculate errors again for consistency
    results["Error"] = (
        results["Actual Grade"] -
        results["Predicted Grade"]
    )

    results["Absolute Error"] = results["Error"].abs()

    # Add original dataset row number for reference
    results.insert(
        0,
        "Dataset Row",
        test_indices
    )

    # Sort by largest prediction errors
    top_errors = results.sort_values(
        by="Absolute Error",
        ascending=False
    ).head(10)

    print("\n--- TOP 10 LARGEST PREDICTION ERRORS ---")

    print(
        top_errors[
            [
                "Dataset Row",
                "Actual Grade",
                "Predicted Grade",
                "Error",
                "Absolute Error",
                "G1",
                "G2",
                "failures",
                "absences",
                "studytime"
            ]
        ].round(2).to_string(index=False)
    )

    # Save top 10 records
    top_errors.to_csv(
        output_file,
        index=False
    )

    print("\nTop 10 error records saved to:", output_file)

    # -------------------------------------
    # 4. CREATE TOP 10 ERROR CHART
    # -------------------------------------

    chart_data = top_errors.copy()

    chart_data["Dataset Row"] = (
        chart_data["Dataset Row"].astype(str)
    )

    chart_data = chart_data.sort_values(
        by="Absolute Error",
        ascending=True
    )

    fig = px.bar(
        chart_data,
        x="Absolute Error",
        y="Dataset Row",
        orientation="h",
        title=f"Largest 10 Prediction Errors - {feature_set_name}",
        hover_data=[
            "Actual Grade",
            "Predicted Grade",
            "Error",
            "G1",
            "G2",
            "failures",
            "absences"
        ],
        labels={
            "Absolute Error": "Absolute Prediction Error",
            "Dataset Row": "Original Dataset Row"
        }
    )

    fig.update_layout(
        template="plotly_white",
        height=550
    )

    chart_file = output_file.replace(
        ".csv",
        ".html"
    )

    fig.write_html(chart_file)
    fig.show()

    print("Error chart saved to:", chart_file)

    # -------------------------------------
    # 5. CREATE RESIDUAL DISTRIBUTION CHART
    # -------------------------------------

    residual_fig = px.scatter(
        results,
        x="Actual Grade",
        y="Error",
        title=f"Residual Analysis - {feature_set_name}",
        hover_data=[
            "Predicted Grade",
            "Absolute Error",
            "G1",
            "G2",
            "failures",
            "absences"
        ],
        labels={
            "Actual Grade": "Actual Final Grade",
            "Error": "Prediction Error (Actual - Predicted)"
        }
    )

    residual_fig.add_hline(
        y=0,
        line_dash="dash"
    )

    residual_fig.update_layout(
        template="plotly_white",
        height=550
    )

    residual_file = output_file.replace(
        ".csv",
        "_residuals.html"
    )

    residual_fig.write_html(residual_file)
    residual_fig.show()

    print("Residual chart saved to:", residual_file)

    # -------------------------------------
    # 6. PRINT ERROR SUMMARY
    # -------------------------------------

    print("\n--- ERROR SUMMARY ---")
    print("Mean Absolute Error:",
          round(results["Absolute Error"].mean(), 3))

    print("Maximum Error:",
          round(results["Absolute Error"].max(), 3))

    print("Minimum Error:",
          round(results["Absolute Error"].min(), 3))

    return results


# -----------------------------------------
# 7. RUN BOTH EXPERIMENTS
# -----------------------------------------

with_grades_results = analyse_errors(
    "data/predictions_with_grades.csv",
    "With Previous Grades",
    "data/largest_errors_with_grades.csv"
)

without_grades_results = analyse_errors(
    "data/predictions_without_grades.csv",
    "Without Previous Grades",
    "data/largest_errors_without_grades.csv"
)


# -----------------------------------------
# 8. FINAL COMPLETION
# -----------------------------------------

print("\n" + "=" * 55)
print("PREDICTION ERROR INVESTIGATION COMPLETED!")
print("=" * 55)

print("\nGenerated files:")
print("- data/largest_errors_with_grades.csv")
print("- data/largest_errors_without_grades.csv")
print("- Two top-error HTML charts")
print("- Two residual HTML charts")
