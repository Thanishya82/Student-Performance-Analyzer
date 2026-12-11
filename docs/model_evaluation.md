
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

## Actual vs Predicted Analysis

The Random Forest model was evaluated using actual versus predicted grade plots and residual analysis.

### With Previous Grades
- Most predictions were relatively close to the ideal prediction line.
- The model achieved an MAE of 1.188, RMSE of 2.007 and R² score of 0.804.
- A few larger prediction errors were observed.

### Without Previous Grades
- Predictions were more scattered around the ideal prediction line.
- The model achieved an MAE of 2.994, RMSE of 3.748 and R² score of 0.315.
- The model tended to overestimate lower grades and underestimate higher grades.

### Residual Analysis

Residuals were calculated using:

`Residual = Actual Grade - Predicted Grade`

The model with previous grades showed errors more concentrated around zero. The model without previous grades showed a noticeable pattern in its residuals, indicating difficulty predicting students at the lower and higher ends of the grade range.

### Conclusion

Including previous academic grades significantly improved the Random Forest model's predictive performance. However, prediction errors remain, and further validation is required before using the model for real-world academic support decisions.

### Investigation of Zero Final Grades

During exploratory data analysis, 38 out of 395 students (9.62%) were found to have a final grade (G3) of zero.

Further investigation showed:

- 13 students had a previous grade (G2) of zero.
- 25 students had a previous grade greater than zero.
- 18 students had no previous academic failures.
- 20 students had at least one previous failure.

These results indicate that previous grades and failure history alone cannot fully explain all zero-grade outcomes. Since the dataset does not provide additional information explaining these cases, the records were retained rather than removed.

This limitation is considered during model evaluation and interpretation.

