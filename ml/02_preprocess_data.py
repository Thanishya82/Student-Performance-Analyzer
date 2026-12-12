
import pandas as pd

# ==========================================
# 1. LOAD BOTH DATASETS
# ==========================================

math_data = pd.read_csv("data/student-mat.csv", sep=";")
portuguese_data = pd.read_csv("data/student-por.csv", sep=";")

print("MATHEMATICS DATASET:", math_data.shape)
print("PORTUGUESE DATASET:", portuguese_data.shape)


# ==========================================
# 2. ADD SUBJECT LABELS
# ==========================================

math_data["subject"] = "Mathematics"
portuguese_data["subject"] = "Portuguese"


# ==========================================
# 3. COMBINE DATASETS
# ==========================================

student_data = pd.concat(
    [math_data, portuguese_data],
    ignore_index=True
)

print("\n--- COMBINED STUDENT DATASET ---")
print("Dataset shape:", student_data.shape)

print("\nFirst 5 records:")
print(student_data.head())

print("\nSubject distribution:")
print(student_data["subject"].value_counts())


# ==========================================
# 4. CHECK MISSING VALUES
# ==========================================

print("\n--- MISSING VALUE CHECK ---")

missing_values = student_data.isnull().sum().sum()

print("Total missing values:", missing_values)


# ==========================================
# 5. CHECK DUPLICATE RECORDS
# ==========================================

print("\n--- DUPLICATE RECORD CHECK ---")

duplicate_count = student_data.duplicated().sum()

print("Number of duplicate records:", duplicate_count)


# ==========================================
# 6. SEPARATE NUMERICAL AND CATEGORICAL COLUMNS
# ==========================================

numerical_columns = student_data.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_columns = student_data.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

print("\n--- NUMERICAL COLUMNS ---")
print(numerical_columns)

print("\n--- CATEGORICAL COLUMNS ---")
print(categorical_columns)

print("Total numerical columns:", len(numerical_columns))
print("Total categorical columns:", len(categorical_columns))


# ==========================================
# 7. PREPARE MATHEMATICS DATA FOR ML
# ==========================================

# Use Mathematics dataset for the initial ML experiment
model_data = math_data.copy()

# Remove subject column because all records are Mathematics
model_data = model_data.drop(columns=["subject"])

print("\n--- ML DATASET ---")
print("Dataset shape:", model_data.shape)


# ==========================================
# 8. DEFINE TARGET VARIABLE
# ==========================================

target = "G3"

print("\nTarget variable:", target)

print("\n--- FINAL GRADE STATISTICS ---")
print(model_data[target].describe())


# ==========================================
# 9. CHECK TARGET DISTRIBUTION
# ==========================================

print("\n--- FINAL GRADE DISTRIBUTION ---")

print(model_data[target].value_counts().sort_index())


# ==========================================
# 10. FINAL VALIDATION
# ==========================================

print("\n--- PREPROCESSING SUMMARY ---")

print("Mathematics records:", len(math_data))
print("Portuguese records:", len(portuguese_data))
print("Combined records:", len(student_data))
print("ML records:", len(model_data))
print("ML columns:", len(model_data.columns))
print("Target column:", target)

print("\nPreliminary data preparation completed successfully!")
