# EduPulse – Development Progress

This document tracks the development, completed features, experiments, and upcoming tasks of EduPulse.

## 1. Project Setup

- Created the GitHub repository.
- Established the local project folder structure.
- Created a Python virtual environment.
- Installed the required dependencies.
- Set up the development environment using VS Code.

## 2. Dataset Exploration

- Selected the UCI Student Performance Dataset.
- Explored Mathematics and Portuguese datasets.
- Analysed numerical and categorical features.
- Checked missing values and duplicate records.
- Generated exploratory data visualizations.
- Examined grade distributions and relationships between student attributes and academic performance.

## 3. Data Preparation

- Selected the Mathematics dataset for the initial machine learning experiments.
- Defined G3 as the target variable (Final Grade).
- Created two feature configurations:
  - With previous grades (G1 and G2).
  - Without previous grades (G1 and G2).
- Identified numerical and categorical features.
- Applied preprocessing and One-Hot Encoding to categorical features.
- Split the dataset into training and testing sets using an 80:20 ratio.

## 4. Machine Learning Model Development

Implemented and compared three regression algorithms:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

Models were evaluated using:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

### Current Best Results

**Random Forest – With Previous Grades**
- MAE: 1.188
- RMSE: 2.007
- R²: 0.804

**Random Forest – Without Previous Grades**
- MAE: 2.994
- RMSE: 3.748
- R²: 0.315

Random Forest currently performs best among the three tested algorithms.

## 5. Model Evaluation and Analysis

- Evaluated Random Forest predictions using actual vs predicted visualizations.
- Generated residual plots to examine prediction errors.
- Compared prediction performance with and without previous academic grades.
- Investigated the largest prediction errors.
- Analysed feature importance using permutation importance.
- Generated feature importance visualizations.
- Investigated students with zero final grades (G3 = 0).
- Compared academic patterns between zero-grade and non-zero-grade students.

### Key Findings

- Including previous academic grades significantly improved prediction performance.
- G2 was the most important feature in the model with previous grades.
- Previous failures and absences were important features in the model without previous grades.
- The Mathematics dataset contained 38 students with zero final grades (9.62%).
- Some zero-grade records could not be fully explained using the available dataset features.

## 6. Upcoming Development

- [ ] Random Forest hyperparameter tuning.
- [ ] Cross-validation and further model validation.
- [ ] Comparison of tuned and baseline models.
- [ ] Final model selection and saving.
- [ ] Explainable AI integration.
- [ ] Student academic risk categorization.
- [ ] Personalized improvement recommendations.
- [ ] Backend development.
- [ ] Frontend dashboard.
- [ ] Testing and final deployment.

---

*This document will be updated as development progresses.*
