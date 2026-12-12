
import pandas as pd

# Load Mathematics dataset
data = pd.read_csv("data/student-mat.csv", sep=";")

print("\n--- ZERO GRADE ANALYSIS ---")

# Separate zero-grade and non-zero-grade records
zero_grades = data[data["G3"] == 0]
non_zero_grades = data[data["G3"] > 0]

print("\nTotal students:", len(data))
print("Students with G3 = 0:", len(zero_grades))
print("Students with G3 > 0:", len(non_zero_grades))

print("\n--- ZERO GRADE RECORDS ---")

columns = [
    "age",
    "sex",
    "studytime",
    "failures",
    "absences",
    "G1",
    "G2",
    "G3",
    "schoolsup",
    "famsup",
    "higher"
]

print(zero_grades[columns].to_string(index=False))

# Compare group averages
comparison = pd.DataFrame({
    "Zero Grade Students": zero_grades[
        ["age", "studytime", "failures", "absences", "G1", "G2"]
    ].mean(),
    "Non-Zero Grade Students": non_zero_grades[
        ["age", "studytime", "failures", "absences", "G1", "G2"]
    ].mean()
})

print("\n--- GROUP COMPARISON ---")
print(comparison.round(2))

# Save the analysis
zero_grades[columns].to_csv(
    "data/zero_grade_records.csv",
    index=False
)

comparison.to_csv(
    "data/zero_grade_comparison.csv"
)

print("\nAnalysis saved successfully!")
