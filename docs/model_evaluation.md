
# Model Training and Evaluation

## 1. Objective

The objective of this experiment is to compare different machine learning algorithms for predicting students' final academic performance.

## 2. Dataset

- Dataset: UCI Student Performance Dataset
- Subject selected: Mathematics
- Total records: 395
- Training records: 316
- Testing records: 79
- Target variable: G3 (Final Grade)

## 3. Algorithms Used

Three regression algorithms were evaluated:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor

## 4. Experimental Setup

Two feature configurations were tested:

- **Experiment 1:** Included all input features, including G1 and G2 (previous grades).
- **Experiment 2:** Excluded G1 and G2 to evaluate predictions without previous academic grades.

An 80:20 training-testing split was used with random_state=42.

## 5. Model Comparison

| Feature Set | Algorithm | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| With Previous Grades | Random Forest | 1.188 | 2.007 | 0.804 |
| With Previous Grades | Decision Tree | 1.316 | 2.571 | 0.678 |
| With Previous Grades | Linear Regression | 1.647 | 2.378 | 0.724 |
| Without Previous Grades | Random Forest | 2.994 | 3.748 | 0.315 |
| Without Previous Grades | Linear Regression | 3.395 | 4.196 | 0.141 |
| Without Previous Grades | Decision Tree | 3.570 | 4.776 | -0.112 |

## 6. Observations

- Random Forest achieved the best performance in both experiments.
- Including previous grades improved prediction accuracy.
- Random Forest achieved an R² score of 0.804 with previous grades.
- Its R² score decreased to 0.315 without previous grades.
- Decision Tree performed poorly without previous grades.

## 7. Conclusion

Random Forest was identified as the best-performing algorithm among the three models tested.

Both feature configurations will be retained for further development of EduPulse, allowing the application to explore predictions with and without previous academic grades.

## 8. Limitations

- The experiment uses a relatively small dataset of 395 records.
- Evaluation was performed using a single train-test split.
- The dataset does not contain unique student identifiers or longitudinal records.
- Results should be validated further before real-world deployment.

