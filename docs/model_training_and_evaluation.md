# EduPulse – Model Training and Evaluation

## 1. Objective

The objective of this experiment is to compare different machine learning regression algorithms for predicting students' final academic performance.

The experiment evaluates how previous academic grades influence prediction accuracy by testing two different feature configurations:

- Models trained using all available input features, including previous grades (G1 and G2).
- Models trained without previous grades (G1 and G2).

The aim is to identify a suitable machine learning algorithm for the EduPulse student academic performance analysis system.

## 2. Dataset Description

The experiment uses the Mathematics dataset from the UCI Student Performance Dataset.

| Parameter | Description |
|---|---|
| Dataset | UCI Student Performance Dataset |
| Subject | Mathematics |
| Total records | 395 |
| Training records | 316 |
| Testing records | 79 |
| Target variable | G3 |
| Prediction type | Regression |
| Grade range | 0–20 |

### Target Variable

**G3 – Final Grade**

G3 represents the student's final Mathematics grade and is used as the target variable for prediction.

### Important Input Features

| Feature | Description |
|---|---|
| G1 | First-period grade |
| G2 | Second-period grade |
| studytime | Weekly study-time category (1–4) |
| failures | Number of previous class failures |
| absences | Number of school absences |
| age | Student's age |
| Medu | Mother's education level |
| Fedu | Father's education level |
| schoolsup | Whether the student receives extra educational support |
| famsup | Whether the student receives family educational support |

The dataset also contains demographic, family, social, and lifestyle-related attributes.

## 3. Data Preprocessing and Feature Preparation

The dataset was examined and prepared before model training.

The preprocessing process included:

1. Loading the Mathematics dataset.
2. Examining the dataset structure and feature types.
3. Separating the target variable (G3) from the input features.
4. Identifying numerical and categorical features.
5. Preparing numerical and categorical preprocessing steps.
6. Encoding categorical variables using One-Hot Encoding.
7. Splitting the dataset into training and testing sets.

### Feature Configurations

Two feature configurations were prepared.

**Experiment 1 – With Previous Grades**

- Includes G1 and G2.
- Contains 32 original input features.
- Produces 58 encoded features after preprocessing.

**Experiment 2 – Without Previous Grades**

- Excludes G1 and G2.
- Contains 30 original input features.
- Produces 56 encoded features after preprocessing.

The preprocessing transformation was fitted using the training data to avoid learning preprocessing parameters from the test data.

## 4. Experimental Setup

An 80:20 train-test split was used.

| Parameter | Value |
|---|---|
| Training proportion | 80% |
| Testing proportion | 20% |
| Random state | 42 |
| Training samples | 316 |
| Testing samples | 79 |

The same train-test split was used for the experiments to make model comparisons consistent.

## 5. Machine Learning Algorithms

Three regression algorithms were evaluated.

### 5.1 Linear Regression

Linear Regression is a supervised machine learning algorithm that models the relationship between input features and a continuous target variable.

It was used as a baseline model for predicting students' final grades.

### 5.2 Decision Tree Regressor

Decision Tree Regression predicts continuous values by dividing the dataset into smaller groups based on feature conditions.

It can capture nonlinear relationships between student attributes and academic performance.

### 5.3 Random Forest Regressor

Random Forest is an ensemble learning algorithm that combines multiple decision trees to generate predictions.

It can capture complex relationships between input features and the target variable.

It achieved the best overall performance among the three algorithms tested in this experiment.

## 6. Model Comparison

The three algorithms were evaluated using two feature configurations.

### 6.1 Experiment 1 – With Previous Grades

This experiment included all input features, including G1 and G2.

| Algorithm | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 1.188 | 2.007 | 0.804 |
| Decision Tree | 1.316 | 2.571 | 0.678 |
| Linear Regression | 1.647 | 2.378 | 0.724 |

**Observation:**

Random Forest achieved the best results, with an MAE of 1.188 and an R² score of 0.804.

Its predictions were relatively close to the actual final grades.

### 6.2 Experiment 2 – Without Previous Grades

This experiment excluded G1 and G2 from the input features.

| Algorithm | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 2.994 | 3.748 | 0.315 |
| Linear Regression | 3.395 | 4.196 | 0.141 |
| Decision Tree | 3.570 | 4.776 | -0.112 |

**Observation:**

Random Forest again achieved the best performance among the three algorithms.

However, its prediction performance decreased considerably when previous academic grades were excluded.

The Decision Tree model achieved a negative R² score, indicating that its predictions were worse than a baseline that predicts the mean of the test-set target values.

## 7. Evaluation Metrics

Three evaluation metrics were used to measure model performance.

### 7.1 Mean Absolute Error (MAE)

MAE measures the average absolute difference between actual and predicted values.

**Formula:**

MAE = (1/n) × Σ |Actual − Predicted|

A lower MAE indicates better prediction accuracy.

For example, an MAE of 1.188 means that the model's predictions differ from actual grades by an average absolute amount of approximately 1.188 grade points on the test set.

### 7.2 Root Mean Squared Error (RMSE)

RMSE measures the square root of the average squared prediction errors.

**Formula:**

RMSE = √[(1/n) × Σ(Actual − Predicted)²]

RMSE gives greater weight to larger prediction errors.

A lower RMSE indicates better performance.

### 7.3 R² Score (Coefficient of Determination)

R² measures how well the model explains variation in the target variable.

**Formula:**

R² = 1 − [Σ(Actual − Predicted)² / Σ(Actual − Mean Actual)²]

**Interpretation:**

- R² close to 1: Strong predictive fit.
- R² close to 0: Limited improvement over predicting the mean.
- Negative R²: Worse performance than predicting the test-set mean.

## 8. Overall Model Comparison and Observations

The comparison produced the following important findings:

1. Random Forest achieved the best performance in both feature configurations.
2. Including previous grades significantly improved prediction performance.
3. Random Forest achieved an R² score of 0.804 with previous grades.
4. Its R² score decreased to 0.315 without previous grades.
5. The Decision Tree model performed poorly without previous grades.
6. Previous academic performance provides important information for predicting final grades.

### Comparison of Random Forest Results

| Metric | With Previous Grades | Without Previous Grades |
|---|---:|---:|
| MAE | 1.188 | 2.994 |
| RMSE | 2.007 | 3.748 |
| R² | 0.804 | 0.315 |

The results indicate that previous academic grades are important predictive features in this dataset.

## 9. Hyperparameter Tuning and Model Comparison

### 9.1 Objective

The objective of this experiment was to determine whether hyperparameter tuning could improve the performance of the baseline Random Forest model.

### 9.2 Experimental Setup

- Algorithm: Random Forest Regressor
- Dataset: Mathematics student performance dataset
- Total records: 395
- Train-test split: 80:20
- Random state: 42
- Cross-validation: 5-fold
- Hyperparameter search: RandomizedSearchCV
- Number of parameter combinations tested: 20

Two feature configurations were evaluated:

1. With previous grades (G1 and G2).
2. Without previous grades (G1 and G2).

### 9.3 Cross-Validation Results

Five-fold cross-validation was performed on the training data to evaluate model consistency.

**With Previous Grades**

| Metric | Mean ± Standard Deviation |
|---|---:|
| MAE | 0.945 ± 0.191 |
| RMSE | 1.494 ± 0.447 |
| R² | 0.890 ± 0.035 |

**Without Previous Grades**

| Metric | Mean ± Standard Deviation |
|---|---:|
| MAE | 2.935 ± 0.284 |
| RMSE | 3.945 ± 0.284 |
| R² | 0.201 ± 0.160 |

**Observations:**

- The model with previous grades showed stronger and more consistent validation performance.
- The model without previous grades showed considerably higher prediction errors.
- One validation fold for the model without previous grades produced a negative R² score (-0.083), indicating weaker performance on that fold.

Cross-validation results represent performance across the training-data folds and should be distinguished from the final held-out test results.

### 9.4 Baseline vs Tuned Model Comparison

| Feature Set | Model | CV MAE | Test MAE | Test RMSE | Test R² |
|---|---|---:|---:|---:|---:|
| With grades | Baseline Random Forest | 0.945 | 1.188 | 2.007 | 0.804 |
| With grades | Tuned Random Forest | 0.936 | 1.200 | 1.999 | 0.805 |
| Without grades | Baseline Random Forest | 2.935 | 2.994 | 3.748 | 0.315 |
| Without grades | Tuned Random Forest | 2.931 | 3.017 | 3.791 | 0.299 |

### 9.5 Observations

- Hyperparameter tuning produced only a very small improvement in cross-validation MAE for both feature configurations.
- For the model with previous grades, test MAE increased slightly from 1.188 to 1.200.
- For the model without previous grades, test MAE increased from 2.994 to 3.017.
- The tuned model without previous grades also showed a decrease in test R² from 0.315 to 0.299.
- The tuned model with previous grades showed a very small increase in R², but its MAE was slightly worse.

### 9.6 Conclusion

Hyperparameter tuning did not produce a meaningful or consistent improvement over the baseline Random Forest model.

Therefore, the baseline Random Forest configuration was retained as the preferred candidate for further development.

The results also reinforce the importance of previous academic grades (G1 and G2) in predicting final grades.

## 10. Feature Importance Analysis

### 10.1 Objective

The objective of feature importance analysis was to identify which input features contributed most to the predictive performance of the Random Forest models.

Permutation importance was used for this analysis.

### 10.2 Methodology

- Algorithm: Random Forest Regressor
- Number of estimators: 200
- Scoring metric: Negative Mean Absolute Error
- Number of repetitions: 20
- Random state: 42
- Evaluation data: Held-out test set

Permutation importance measures the increase in prediction error when the values of a feature are randomly shuffled.

A higher importance value indicates that the model's performance depends more on that feature.

### 10.3 Results – With Previous Grades

| Feature | Mean Permutation Importance | Standard Deviation |
|---|---:|---:|
| G2 | 3.5296 | 0.3534 |
| absences | 0.3142 | 0.1046 |
| studytime | 0.0236 | 0.0055 |
| age | 0.0185 | 0.0180 |
| G1 | 0.0141 | 0.0161 |
| internet | 0.0090 | - |
| traveltime | 0.0078 | - |
| health | 0.0066 | - |
| goout | 0.0060 | - |

### 10.4 Results – Without Previous Grades

| Feature | Mean Permutation Importance | Standard Deviation |
|---|---:|---:|
| failures | 0.4974 | 0.1318 |
| absences | 0.3444 | 0.1576 |
| goout | 0.1032 | 0.0493 |
| sex | 0.0860 | 0.0354 |
| Mjob | 0.0718 | - |
| Medu | 0.0713 | - |
| schoolsup | 0.0685 | - |
| guardian | 0.0633 | - |
| Fjob | 0.0499 | - |
| romantic | 0.0482 | - |
| age | 0.0350 | - |
| Walc | 0.0321 | - |
| studytime | 0.0299 | - |

*Standard deviations are shown where the recorded experiment results are available. Dashes indicate values not included in the recorded summary.*

### 10.5 Key Findings

**With Previous Grades:**

- G2 had the highest permutation importance (3.5296), making it the dominant predictive feature.
- Absences were the next most important feature (0.3142).
- G1 had relatively low importance when G2 was already included.
- The lower conditional importance of G1 may be related to its overlap with information captured by G2.

**Without Previous Grades:**

- Previous class failures had the highest importance (0.4974).
- Absences were the second most important feature (0.3444).
- Other features such as going out, sex, parental occupation, and parental education showed smaller contributions.

### 10.6 Conclusion

The feature importance results show that the model relies heavily on previous academic performance when it is available.

When previous grades are excluded, previous failures and absences become more influential.

Permutation importance describes the model's reliance on features and does not establish causal relationships between student attributes and academic performance.

## 11. Prediction Error Analysis

### 11.1 Objective

The objective of prediction error analysis was to examine how the Random Forest models performed on individual test records and identify cases with larger differences between actual and predicted grades.

### 11.2 Evaluation Results

| Feature Configuration | Test MAE | Maximum Absolute Error |
|---|---:|---:|
| With Previous Grades | 1.188 | 7.410 |
| Without Previous Grades | 2.994 | 10.495 |

### 11.3 Residual Analysis

Residuals were calculated using:

Residual = Actual Grade − Predicted Grade

Interpretation:

- Positive residual: The model underpredicted the actual grade.
- Negative residual: The model overpredicted the actual grade.
- Residual close to zero: The prediction was close to the actual grade.

### 11.4 Key Observations

- The model with previous grades generally produced smaller prediction errors.
- The largest errors were observed in a small number of individual test records.
- The model without previous grades showed a tendency to overpredict some low final grades and underpredict some high final grades.
- This behaviour is consistent with predictions being closer to the average when strong academic-history information is unavailable.
- Some records with zero final grades also produced substantial prediction errors.

### 11.5 Conclusion

The error analysis indicates that overall model performance does not guarantee equally accurate predictions for every student.

Individual predictions should therefore be interpreted carefully, especially for records with unusual academic patterns.

## 12. Analysis of Zero Final Grades

### 12.1 Objective

This analysis examined records in which students had a final Mathematics grade of zero (G3 = 0).

The purpose was to explore whether these records showed patterns that differed from students with non-zero final grades.

### 12.2 Dataset Findings

- Total Mathematics records: 395
- Records with G3 = 0: 38
- Percentage of zero-grade records: 9.62%

### 12.3 Comparison of Group Averages

| Feature | G3 = 0 | G3 > 0 |
|---|---:|---:|
| Age | 17.08 | 16.66 |
| Studytime | 1.97 | 2.04 |
| Failures | 0.92 | 0.27 |
| Absences | 0.00 | 6.32 |
| G1 | 7.53 | 11.27 |
| G2 | 4.66 | 11.36 |

### 12.4 Additional Findings

- All 38 zero-grade records had zero recorded absences in this dataset.
- 13 students with G3 = 0 also had G2 = 0.
- The remaining 25 students had G2 greater than zero.
- Among the zero-grade records:
  - 18 had no previous class failures.
  - 10 had one previous failure.
  - 5 had two previous failures.
  - 5 had three previous failures.

### 12.5 Observations

- The zero-grade group had lower average G1 and G2 grades than the non-zero-grade group.
- The average number of previous failures was higher in the zero-grade group.
- The recorded absence pattern was unexpected because all zero-grade records had zero absences.
- The available dataset does not explain why these students received zero final grades.

### 12.6 Conclusion

The analysis identified differences between students with zero and non-zero final grades.

However, these patterns do not establish the reasons behind zero grades or prove that any particular feature caused the outcome.

Additional contextual information would be required to investigate these cases further.

## 13. Model Saving and Serialization

### 13.1 Objective

After comparing the algorithms and evaluating their performance, the selected baseline Random Forest models were saved for integration with the EduPulse backend.

### 13.2 Implementation

A separate model-saving script, `13_save_model.py`, was developed.

The script:

1. Loads the Mathematics dataset.
2. Prepares the two feature configurations.
3. Trains the selected baseline Random Forest models using the complete Mathematics dataset.
4. Saves the trained models using Joblib.
5. Stores model information and evaluation metadata.

### 13.3 Saved Files

The following files were created inside the `models/` directory:

| File | Description |
|---|---|
| `student_performance_with_grades.pkl` | Random Forest model using G1 and G2 |
| `student_performance_without_grades.pkl` | Random Forest model excluding G1 and G2 |
| `model_information.pkl` | Stored model configuration and evaluation information |

### 13.4 Model Selection

The baseline Random Forest models were retained because hyperparameter tuning did not produce a meaningful improvement in test performance.

Both model configurations were saved to support prediction requests with or without previous academic grades.

### 13.5 Important Evaluation Note

The saved models were retrained using all 395 Mathematics records.

The previously reported test metrics (MAE, RMSE and R²) were obtained from the original 80:20 train-test experiment using 316 training records and 79 testing records.

These historical test metrics should not be interpreted as newly measured test performance of the models retrained on all 395 records.

### 13.6 Conclusion

Both selected Random Forest models were successfully saved and verified for loading and prediction.

These serialized models are used by the EduPulse FastAPI backend to generate final-grade predictions.

## 14. Overall Findings and Conclusion

The experiments provided the following major findings:

1. Random Forest performed better than Linear Regression and Decision Tree Regression in both feature configurations.
2. Including previous grades (G1 and G2) significantly improved prediction performance.
3. The model with previous grades achieved a test MAE of 1.188 and R² of 0.804.
4. The model without previous grades achieved a test MAE of 2.994 and R² of 0.315.
5. Cross-validation supported the stronger performance of the model with previous grades.
6. Hyperparameter tuning did not produce a meaningful improvement over the baseline Random Forest models.
7. G2 was the most influential feature in the model with previous grades.
8. Previous failures and absences were the most influential features in the model without previous grades.
9. Prediction error analysis showed that some individual records had considerably larger errors than the average.
10. Analysis of zero final grades identified differences in academic patterns, but the available dataset could not explain the reasons behind those outcomes.
11. Both baseline Random Forest models were saved using Joblib for backend integration.

Overall, the baseline Random Forest model with previous grades showed the strongest predictive performance in the experiments.

The two model configurations provide flexibility depending on whether previous academic grades are available.

## 15. Limitations

- The experiment uses a relatively small dataset containing 395 Mathematics records.
- Evaluation initially uses one fixed train-test split.
- The dataset represents a particular student population and may not generalize equally well to other institutions or populations.
- The dataset does not contain unique student identifiers or longitudinal records for tracking individual student progress over time.
- Feature importance indicates predictive reliance, not causation.
- The model's predictions are estimates and should not be treated as guaranteed final grades.
- The model without G1 and G2 is not necessarily an early-semester model because other input features may not all be available at the beginning of a semester.

---

*This document records the machine learning experiments, evaluation results, findings, and model preparation completed for EduPulse. Backend and frontend implementation details are documented separately in the project development progress file.*
