
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================================
# 1. LOAD DATASET
# ==========================================

student_data = pd.read_csv("data/student-mat.csv", sep=";")

print("--- DATASET ---")
print("Dataset shape:", student_data.shape)


# ==========================================
# 2. DEFINE TARGET AND FEATURES
# ==========================================

target = "G3"

X = student_data.drop(columns=[target])
y = student_data[target]

# Feature set 1: Includes previous grades
X_model1 = X.copy()

# Feature set 2: Excludes previous grades
X_model2 = X.drop(columns=["G1", "G2"])

print("\nModel 1 features:", X_model1.shape[1])
print("Model 2 features:", X_model2.shape[1])


# ==========================================
# 3. TRAIN-TEST SPLIT
# ==========================================

indices = np.arange(len(student_data))

train_indices, test_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=42
)

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]


# ==========================================
# 4. CREATE MODEL PIPELINE
# ==========================================

def create_pipeline(X, algorithm):

    numerical_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "str", "category"]
    ).columns.tolist()

    # Scale numerical features for Linear Regression
    if algorithm == "Linear Regression":
        numerical_transformer = StandardScaler()
    else:
        numerical_transformer = "passthrough"

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, numerical_columns),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_columns
            )
        ]
    )

    if algorithm == "Linear Regression":
        model = LinearRegression()

    elif algorithm == "Decision Tree":
        model = DecisionTreeRegressor(random_state=42)

    else:
        model = RandomForestRegressor(
            n_estimators=200,
            random_state=42
        )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    return pipeline


# ==========================================
# 5. DEFINE ALGORITHMS
# ==========================================

algorithms = {
    "Linear Regression": LinearRegression,
    "Decision Tree": DecisionTreeRegressor,
    "Random Forest": RandomForestRegressor
}

feature_sets = {
    "With Previous Grades": X_model1,
    "Without Previous Grades": X_model2
}


# ==========================================
# 6. TRAIN AND EVALUATE MODELS
# ==========================================

results = []

for feature_name, X_features in feature_sets.items():

    X_train = X_features.iloc[train_indices]
    X_test = X_features.iloc[test_indices]

    for algorithm_name in algorithms:

        print("\nTraining:", algorithm_name)
        print("Feature set:", feature_name)

        pipeline = create_pipeline(X_features, algorithm_name)

        # Train the model
        pipeline.fit(X_train, y_train)

        # Make predictions
        predictions = pipeline.predict(X_test)

        # Calculate evaluation metrics
        mae = mean_absolute_error(y_test, predictions)

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        r2 = r2_score(y_test, predictions)

        results.append({
            "Feature Set": feature_name,
            "Algorithm": algorithm_name,
            "MAE": round(mae, 3),
            "RMSE": round(rmse, 3),
            "R2 Score": round(r2, 3)
        })


# ==========================================
# 7. DISPLAY MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

print("\n\n========== MODEL COMPARISON ==========")

print(
    results_df.sort_values(
        by=["Feature Set", "MAE"]
    ).to_string(index=False)
)


# ==========================================
# 8. SAVE RESULTS
# ==========================================

results_df.to_csv(
    "data/model_comparison.csv",
    index=False
)

print("\nResults saved to data/model_comparison.csv")

print("\nModel training and evaluation completed!")
