
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder


# ==========================================
# 1. LOAD THE MATHEMATICS DATASET
# ==========================================

student_data = pd.read_csv("data/student-mat.csv", sep=";")

print("--- ORIGINAL DATASET ---")
print("Dataset shape:", student_data.shape)


# ==========================================
# 2. DEFINE TARGET VARIABLE
# ==========================================

target = "G3"

# Remove target from input features
X = student_data.drop(columns=[target])
y = student_data[target]

print("\nTarget variable:", target)
print("Input features:", X.shape[1])


# ==========================================
# 3. CREATE TWO FEATURE SETS
# ==========================================

# MODEL 1: Includes previous grades G1 and G2
X_model1 = X.copy()

# MODEL 2: Excludes previous grades G1 and G2
X_model2 = X.drop(columns=["G1", "G2"])

print("\n--- FEATURE SETS ---")
print("Model 1 features:", X_model1.shape[1])
print("Model 2 features:", X_model2.shape[1])


# ==========================================
# 4. IDENTIFY NUMERICAL AND CATEGORICAL FEATURES
# ==========================================

def identify_columns(data):

    numerical_columns = data.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = data.select_dtypes(
        include=["object", "str", "category"]
    ).columns.tolist()

    return numerical_columns, categorical_columns


num_cols_1, cat_cols_1 = identify_columns(X_model1)
num_cols_2, cat_cols_2 = identify_columns(X_model2)

print("\n--- MODEL 1 COLUMN TYPES ---")
print("Numerical:", len(num_cols_1))
print("Categorical:", len(cat_cols_1))

print("\n--- MODEL 2 COLUMN TYPES ---")
print("Numerical:", len(num_cols_2))
print("Categorical:", len(cat_cols_2))


# ==========================================
# 5. SPLIT DATA INTO TRAINING AND TESTING SETS
# ==========================================

# Create the same row split for both models
indices = np.arange(len(student_data))

train_indices, test_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=42
)

# Split target values
y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]

# Split Model 1 features
X1_train = X_model1.iloc[train_indices]
X1_test = X_model1.iloc[test_indices]

# Split Model 2 features
X2_train = X_model2.iloc[train_indices]
X2_test = X_model2.iloc[test_indices]

print("\n--- DATA SPLIT ---")
print("Training records:", len(train_indices))
print("Testing records:", len(test_indices))


# ==========================================
# 6. CREATE PREPROCESSING FUNCTION
# ==========================================

def prepare_data(X_train, X_test, numerical_columns, categorical_columns):

    # Numerical columns are passed through unchanged.
    # Categorical columns are converted using One-Hot Encoding.

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numerical_columns),

            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns)
        ]
    )

    # Learn transformations only from training data
    X_train_processed = preprocessor.fit_transform(X_train)

    # Apply the learned transformations to test data
    X_test_processed = preprocessor.transform(X_test)

    return X_train_processed, X_test_processed, preprocessor


# ==========================================
# 7. PREPARE MODEL 1 DATA
# ==========================================

X1_train_processed, X1_test_processed, preprocessor1 = prepare_data(
    X1_train,
    X1_test,
    num_cols_1,
    cat_cols_1
)


# ==========================================
# 8. PREPARE MODEL 2 DATA
# ==========================================

X2_train_processed, X2_test_processed, preprocessor2 = prepare_data(
    X2_train,
    X2_test,
    num_cols_2,
    cat_cols_2
)


# ==========================================
# 9. DISPLAY FINAL RESULTS
# ==========================================

print("\n--- MODEL 1: WITH PREVIOUS GRADES ---")

print("Training features:", X1_train_processed.shape)
print("Testing features:", X1_test_processed.shape)


print("\n--- MODEL 2: WITHOUT PREVIOUS GRADES ---")

print("Training features:", X2_train_processed.shape)
print("Testing features:", X2_test_processed.shape)


print("\n--- TARGET DATA ---")

print("Training target:", y_train.shape)
print("Testing target:", y_test.shape)


# ==========================================
# 10. FINAL VALIDATION
# ==========================================

print("\n--- FINAL VALIDATION ---")

print("Model 1 training records:", X1_train_processed.shape[0])
print("Model 1 testing records:", X1_test_processed.shape[0])

print("Model 2 training records:", X2_train_processed.shape[0])
print("Model 2 testing records:", X2_test_processed.shape[0])

print("Target training records:", len(y_train))
print("Target testing records:", len(y_test))

print("\nFeature preparation completed successfully!")
