
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    KFold,
    cross_val_score,
    RandomizedSearchCV
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

data = pd.read_csv("data/student-mat.csv", sep=";")

y = data["G3"]

X_with_grades = data.drop(columns=["G3"])
X_without_grades = data.drop(columns=["G1", "G2", "G3"])


# --------------------------------------------------
# 2. DEFINE RANDOM FOREST PARAMETERS TO TEST
# --------------------------------------------------

parameter_grid = {
    "model__n_estimators": [100, 200, 300, 500],
    "model__max_depth": [None, 10, 15, 20],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": ["sqrt", 0.7, 1.0]
}


# --------------------------------------------------
# 3. FUNCTION TO CREATE MODEL PIPELINE
# --------------------------------------------------

def create_pipeline(X):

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

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestRegressor(random_state=42, n_jobs=-1)
        )
    ])

    return pipeline


# --------------------------------------------------
# 4. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    rmse = mean_squared_error(
        y_test,
        predictions
    ) ** 0.5

    r2 = r2_score(y_test, predictions)

    return mae, rmse, r2


# --------------------------------------------------
# 5. BASELINE VS TUNED MODEL
# --------------------------------------------------

def compare_models(X, y, feature_set_name):

    print("\n" + "=" * 65)
    print("MODEL IMPROVEMENT:", feature_set_name)
    print("=" * 65)

    # Keep the same split used in earlier experiments
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    pipeline = create_pipeline(X)

    # ----------------------------------------------
    # BASELINE MODEL
    # ----------------------------------------------

    print("\nTraining baseline Random Forest...")

    baseline_model = pipeline.set_params(
        model__n_estimators=200,
        model__max_depth=None,
        model__min_samples_split=2,
        model__min_samples_leaf=1,
        model__max_features=1.0
    )

    baseline_cv_scores = cross_val_score(
        baseline_model,
        X_train,
        y_train,
        cv=cv,
        scoring="neg_mean_absolute_error",
        n_jobs=1
    )

    baseline_model.fit(X_train, y_train)

    baseline_mae, baseline_rmse, baseline_r2 = evaluate_model(
        baseline_model,
        X_test,
        y_test
    )

    print("\nBaseline Results:")
    print(f"CV MAE:   {-baseline_cv_scores.mean():.3f}")
    print(f"Test MAE: {baseline_mae:.3f}")
    print(f"Test RMSE: {baseline_rmse:.3f}")
    print(f"Test R2:  {baseline_r2:.3f}")

    # ----------------------------------------------
    # HYPERPARAMETER TUNING
    # ----------------------------------------------

    print("\nSearching for better hyperparameters...")

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameter_grid,
        n_iter=20,
        scoring="neg_mean_absolute_error",
        cv=cv,
        random_state=42,
        n_jobs=-1,
        refit=True
    )

    search.fit(X_train, y_train)

    tuned_model = search.best_estimator_

    tuned_mae, tuned_rmse, tuned_r2 = evaluate_model(
        tuned_model,
        X_test,
        y_test
    )

    print("\nBest Hyperparameters:")
    print(search.best_params_)

    print("\nTuned Model Results:")
    print(f"CV MAE:   {-search.best_score_:.3f}")
    print(f"Test MAE: {tuned_mae:.3f}")
    print(f"Test RMSE: {tuned_rmse:.3f}")
    print(f"Test R2:  {tuned_r2:.3f}")

    # ----------------------------------------------
    # COMPARISON
    # ----------------------------------------------

    print("\nBaseline vs Tuned Comparison:")

    print(
        f"MAE improvement: "
        f"{baseline_mae - tuned_mae:.3f}"
    )

    print(
        f"RMSE improvement: "
        f"{baseline_rmse - tuned_rmse:.3f}"
    )

    print(
        f"R2 improvement: "
        f"{tuned_r2 - baseline_r2:.3f}"
    )

    return [
        {
            "Feature Set": feature_set_name,
            "Model": "Baseline Random Forest",
            "CV MAE": -baseline_cv_scores.mean(),
            "CV MAE Std": baseline_cv_scores.std(),
            "Test MAE": baseline_mae,
            "Test RMSE": baseline_rmse,
            "Test R2": baseline_r2,
            "Best Parameters": "Default baseline settings"
        },
        {
            "Feature Set": feature_set_name,
            "Model": "Tuned Random Forest",
            "CV MAE": -search.best_score_,
            "CV MAE Std": search.cv_results_["std_test_score"][
                search.best_index_
            ],
            "Test MAE": tuned_mae,
            "Test RMSE": tuned_rmse,
            "Test R2": tuned_r2,
            "Best Parameters": str(search.best_params_)
        }
    ]


# --------------------------------------------------
# 6. RUN BOTH EXPERIMENTS
# --------------------------------------------------

all_results = []

all_results.extend(
    compare_models(
        X_with_grades,
        y,
        "WITH Previous Grades"
    )
)

all_results.extend(
    compare_models(
        X_without_grades,
        y,
        "WITHOUT Previous Grades"
    )
)


# --------------------------------------------------
# 7. SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    "data/hyperparameter_tuning_comparison.csv",
    index=False
)

print("\n" + "=" * 65)
print("FINAL MODEL COMPARISON")
print("=" * 65)

print(
    results_df[
        [
            "Feature Set",
            "Model",
            "CV MAE",
            "Test MAE",
            "Test RMSE",
            "Test R2"
        ]
    ].round(3).to_string(index=False)
)

print("\nResults saved to:")
print("data/hyperparameter_tuning_comparison.csv")
