
import pandas as pd

# Load the student datasets
math_data = pd.read_csv("data/student-mat.csv", sep=";")
portuguese_data = pd.read_csv("data/student-por.csv", sep=";")

# Display basic information
print("MATHEMATICS DATASET")
print("Shape:", math_data.shape)
print(math_data.head())

print("\nPORTUGUESE DATASET")
print("Shape:", portuguese_data.shape)
print(portuguese_data.head())

# Check dataset information
print("\nMATHEMATICS DATASET INFORMATION")
math_data.info()


# Exploratory Data Analysis

# 1. Check missing values
print("\n--- MISSING VALUES ---")
print(math_data.isnull().sum().sum())

# 2. Statistical summary
print("\n--- STATISTICAL SUMMARY ---")
print(math_data.describe())

# 3. Average final grade
print("\n--- AVERAGE FINAL GRADE ---")
print(math_data["G3"].mean())

# 4. Highest and lowest final grades
print("\n--- GRADE RANGE ---")
print("Highest grade:", math_data["G3"].max())
print("Lowest grade:", math_data["G3"].min())

# 5. Grade distribution
print("\n--- FINAL GRADE DISTRIBUTION ---")
print(math_data["G3"].value_counts().sort_index())

# 6. Average study time
print("\n--- AVERAGE STUDY TIME ---")
print(math_data["studytime"].mean())

# 7. Average absences
print("\n--- AVERAGE ABSENCES ---")
print(math_data["absences"].mean())


import plotly.express as px

# 1. Distribution of final grades
fig1 = px.histogram(
    math_data,
    x="G3",
    title="Distribution of Student Final Grades",
    labels={"G3": "Final Grade"},
    nbins=20
)
fig1.show()

# 2. Study time vs final grade
fig2 = px.box(
    math_data,
    x="studytime",
    y="G3",
    title="Study Time vs Final Grade",
    labels={
        "studytime": "Weekly Study Time Category",
        "G3": "Final Grade"
    }
)
fig2.show()

# 3. Absences vs final grade
fig3 = px.scatter(
    math_data,
    x="absences",
    y="G3",
    title="Absences vs Final Grade",
    labels={
        "absences": "Number of Absences",
        "G3": "Final Grade"
    }
)
fig3.show()

fig1.write_html("data/grade_distribution.html")
fig2.write_html("data/studying_vs_grade.html")
fig3.write_html("data/absences_vs_grade.html")

print("\nAll visualizations saved sucessfully!")