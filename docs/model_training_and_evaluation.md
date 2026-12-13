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

Some important features used in the experiments include:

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
6. Encoding categorical variables for machine learning.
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

The same train-test split was used for the experiments to make the model comparisons consistent.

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

However, its prediction accuracy decreased considerably when previous academic grades were excluded.

The Decision Tree model achieved a negative R² score, indicating that its predictions were worse than a baseline that predicts the mean of the test-set target values.

## 7. Evaluation Metrics

Three evaluation metrics were used to measure model performance.

### 7.1 Mean Absolute Error (MAE)

MAE measures the average absolute difference between actual and predicted values.

Formula:

MAE = (1/n) × Σ |Actual − Predicted|

A lower MAE indicates better prediction accuracy.

For example, an MAE of 1.188 means that the model's predictions differ from actual grades by an average absolute amount of approximately 1.188 grade points on the test set.

### 7.2 Root Mean Squared Error (RMSE)

RMSE measures the square root of the average squared prediction errors.

Formula:

RMSE = √[(1/n) × Σ(Actual − Predicted)²]

RMSE gives greater weight to larger prediction errors.

A lower RMSE indicates better performance.

### 7.3 R² Score (Coefficient of Determination)

R² measures how well the model explains variation in the target variable.

Formula:

R² = 1 − [Σ(Actual − Predicted)² / Σ(Actual − Mean Actual)²]

Interpretation:

- R² close to 1: Strong predictive fit.
- R² close to 0: Limited improvement over predicting the mean.
- Negative R²: Worse performance than predicting the test-set mean.

## 8. Overall Model Comparison and Observations

The comparison produced the following important findings:

1. Random Forest achieved the best performance in both feature configurations.
2. Including previous grades significantly improved prediction accuracy.
3. Random Forest achieved an R² score of 0.804 with previous grades.
4. Its R² score decreased to 0.315 without previous grades.
5. The Decision Tree model performed poorly without previous grades.
6. Previous academic performance provides important information for predicting final grades.

### Comparison of Random Forest Results

| Metric | With Previous Grades | Without Previous Grades |
|

## 9. Hyperparameter Tuning and Model Comparison

### Objective
The objective of this experiment was to determine whether hyperparameter tuning could improve the performance of the baseline Random Forest model.

### Experimental Setup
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

### Results

| Feature Set | Model | CV MAE | Test MAE | Test RMSE | Test R² |
|---|---|---:|---:|---:|---:|
| With grades | Baseline Random Forest | 0.945 | 1.188 | 2.007 | 0.804 |
| With grades | Tuned Random Forest | 0.936 | 1.200 | 1.999 | 0.805 |
| Without grades | Baseline Random Forest | 2.935 | 2.994 | 3.748 | 0.315 |
| Without grades | Tuned Random Forest | 2.931 | 3.017 | 3.791 | 0.299 |

### Observations
- Hyperparameter tuning produced only a very small improvement in cross-validation MAE for both feature configurations.
- For the model with previous grades, test MAE increased slightly from 1.188 to 1.200.
- For the model without previous grades, test MAE increased from 2.994 to 3.017.
- The tuned model without previous grades also showed a decrease in test R² from 0.315 to 0.299.
- The baseline model therefore remains preferable based on the current test-set results.

### Conclusion
Hyperparameter tuning did not produce a meaningful or consistent improvement over the baseline Random Forest model. The baseline configuration remains the preferred candidate for further evaluation.

The results also reinforce the importance of previous academic grades (G1 and G2) in predicting final grades.

### Limitations
The experiment uses a relatively small dataset and one fixed train-test split. The results should not be interpreted as proof that the baseline model will generalize equally well to all student populations.
