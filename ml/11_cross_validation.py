
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor


# 1. Load the Mathematics dataset
data = pd.read_csv("data/student-mat.csv", sep=";")

print("Dataset shape:", data.shape)


# 2. Separate target and features
y = data["G3"]

# Feature set 1: Includes previous grades G1 and G2
X_with_grades = data.drop(columns=["G3"])

# Feature set 2: Excludes previous grades G1 and G2
X_without_grades = data.drop(columns=["G1", "G2", "G3"])


# 3. Function to perform cross-validation
def evaluate_model(X, y, feature_set_name):

    print("\n" + "=" * 60)
    print("CROSS-VALIDATION:", feature_set_name)
    print("=" * 60)

    # Identify numeric and categorical columns
    numeric_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "str", "category"]
    ).columns.tolist()

    # Preprocessing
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

    # Random Forest model
    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )

    # Complete pipeline
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    # Keep the original test set separate
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Five-fold cross-validation on training data only
    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "MAE": "neg_mean_absolute_error",
            "RMSE": "neg_root_mean_squared_error",
            "R2": "r2"
        },
        n_jobs=-1
    )

    # Convert negative error scores into positive values
    mae_scores = -scores["test_MAE"]
    rmse_scores = -scores["test_RMSE"]
    r2_scores = scores["test_R2"]

    print("\nResults for each fold:")

    for i in range(5):
        print(
            f"Fold {i + 1}: "
            f"MAE = {mae_scores[i]:.3f}, "
            f"RMSE = {rmse_scores[i]:.3f}, "
            f"R2 = {r2_scores[i]:.3f}"
        )

    print("\nAverage Cross-Validation Results:")
    print(f"MAE:  {mae_scores.mean():.3f} ± {mae_scores.std():.3f}")
    print(f"RMSE: {rmse_scores.mean():.3f} ± {rmse_scores.std():.3f}")
    print(f"R2:   {r2_scores.mean():.3f} ± {r2_scores.std():.3f}")


# 4. Evaluate both feature sets
evaluate_model(
    X_with_grades,
    y,
    "WITH Previous Grades (G1 and G2)"
)

evaluate_model(
    X_without_grades,
    y,
    "WITHOUT Previous Grades (G1 and G2)"
)
