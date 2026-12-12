
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance


# ==========================================
# 1. LOAD DATASET
# ==========================================

student_data = pd.read_csv(
    "data/student-mat.csv",
    sep=";"
)

print("\n--- DATASET INFORMATION ---")
print("Dataset shape:", student_data.shape)


# ==========================================
# 2. DEFINE TARGET AND FEATURES
# ==========================================

target = "G3"

X = student_data.drop(columns=[target])
y = student_data[target]

print("Target variable:", target)


# ==========================================
# 3. CREATE TWO FEATURE SETS
# ==========================================

# Feature Set 1: Includes previous grades
X_with_grades = X.copy()

# Feature Set 2: Excludes previous grades
X_without_grades = X.drop(
    columns=["G1", "G2"]
)

print("\n--- FEATURE SETS ---")
print("With previous grades:", X_with_grades.shape[1])
print("Without previous grades:", X_without_grades.shape[1])


# ==========================================
# 4. CREATE TRAIN-TEST SPLIT
# ==========================================

indices = np.arange(len(student_data))

train_indices, test_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=42
)

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]

print("\n--- DATA SPLIT ---")
print("Training records:", len(train_indices))
print("Testing records:", len(test_indices))


# ==========================================
# 5. FUNCTION FOR FEATURE IMPORTANCE
# ==========================================

def analyse_features(X_features, feature_set_name):

    # Separate training and testing features
    X_train = X_features.iloc[train_indices]
    X_test = X_features.iloc[test_indices]

    # Identify numerical columns
    numerical_columns = X_features.select_dtypes(
        include=["number"]
    ).columns.tolist()

    # Identify categorical columns
    categorical_columns = X_features.select_dtypes(
        include=["object", "str", "category"]
    ).columns.tolist()

    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                "passthrough",
                numerical_columns
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_columns
            )
        ]
    )

    # Random Forest model
    random_forest = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )

    # Create complete pipeline
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", random_forest)
        ]
    )

    # Train the model
    pipeline.fit(X_train, y_train)

    print("\nModel training completed:", feature_set_name)

    # Calculate permutation importance
    importance = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=20,
        random_state=42,
        n_jobs=-1
    )

    # Create importance DataFrame
    importance_df = pd.DataFrame({
        "Feature": X_features.columns,
        "Importance": importance.importances_mean,
        "Std_Deviation": importance.importances_std
    })

    # Sort features by importance
    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    ).reset_index(drop=True)

    # Display results
    print("\n======================================")
    print(feature_set_name)
    print("======================================")

    print(
        importance_df.head(15).to_string(index=False)
    )

    # Save each experiment separately
    if feature_set_name == "With Previous Grades":

        filename = "data/feature_importance_with_grades.csv"

    else:

        filename = "data/feature_importance_without_grades.csv"

    importance_df.to_csv(
        filename,
        index=False
    )

    print("\nSaved results to:", filename)

    return importance_df


# ==========================================
# 6. ANALYSE BOTH FEATURE SETS
# ==========================================

print("\n\n--- EXPERIMENT 1 ---")

with_grades_results = analyse_features(
    X_with_grades,
    "With Previous Grades"
)


print("\n\n--- EXPERIMENT 2 ---")

without_grades_results = analyse_features(
    X_without_grades,
    "Without Previous Grades"
)


# ==========================================
# 7. FINAL VALIDATION
# ==========================================

print("\n--- FINAL VALIDATION ---")

print(
    "With grades features analysed:",
    len(with_grades_results)
)

print(
    "Without grades features analysed:",
    len(without_grades_results)
)

print("\nGenerated files:")

print("- data/feature_importance_with_grades.csv")
print("- data/feature_importance_without_grades.csv")

print("\nFeature importance analysis completed successfully!")
