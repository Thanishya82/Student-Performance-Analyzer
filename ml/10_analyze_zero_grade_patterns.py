
import pandas as pd

data = pd.read_csv("data/student-mat.csv", sep=";")

zero = data[data["G3"] == 0]

print("\n--- ZERO GRADE PATTERN ANALYSIS ---")

print("\n1. G2 distribution among zero-grade students:")
print(zero["G2"].value_counts().sort_index())

print("\n2. Zero G3 students with G2 greater than zero:")
g2_positive = zero[zero["G2"] > 0]

print("Count:", len(g2_positive))
print(g2_positive[["G1", "G2", "G3", "failures", "studytime"]].to_string(index=False))

print("\n3. Zero G3 students grouped by previous failures:")
print(zero["failures"].value_counts().sort_index())

print("\n4. Zero G3 students grouped by G2:")
print(
    zero.groupby("G2").size()
    .reset_index(name="Student Count")
    .to_string(index=False)
)

print("\n5. Percentage of zero G3 students:")
print(round(len(zero) / len(data) * 100, 2), "%")
