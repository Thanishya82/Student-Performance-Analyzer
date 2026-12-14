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

## 6. Cross-Validation and Model Improvement

- Implemented 5-fold cross-validation for the Random Forest model.
- Evaluated both feature configurations:
  - With previous grades (G1 and G2).
  - Without previous grades (G1 and G2).
- Analysed MAE, RMSE and R² scores across five validation folds.
- Observed more consistent performance when previous grades were included.
- Implemented RandomizedSearchCV for Random Forest hyperparameter tuning.
- Experimented with different combinations of model parameters.
- Compared baseline and tuned Random Forest models.
- Found that hyperparameter tuning did not produce a meaningful improvement in test performance.
- Retained the baseline Random Forest as the preferred model candidate.

### Cross-Validation Results

**With Previous Grades**
- MAE: 0.945 ± 0.191
- RMSE: 1.494 ± 0.447
- R²: 0.890 ± 0.035

**Without Previous Grades**
- MAE: 2.935 ± 0.284
- RMSE: 3.945 ± 0.284
- R²: 0.201 ± 0.160

### Baseline vs Tuned Model Comparison

| Feature Configuration | Model | Test MAE | Test RMSE | Test R² |
|---|---|---:|---:|---:|
| With Previous Grades | Baseline Random Forest | 1.188 | 2.007 | 0.804 |
| With Previous Grades | Tuned Random Forest | 1.200 | 1.999 | 0.805 |
| Without Previous Grades | Baseline Random Forest | 2.994 | 3.748 | 0.315 |
| Without Previous Grades | Tuned Random Forest | 3.017 | 3.791 | 0.299 |

## 7. Model Saving and Serialization

- Created a model-saving script (`13_save_model.py`).
- Retrained both baseline Random Forest models using the complete Mathematics dataset.
- Saved the trained models using Joblib.
- Created two separate model files:
  - `student_performance_with_grades.pkl`
  - `student_performance_without_grades.pkl`
- Saved model configuration and evaluation information.
- Verified that the saved model could be loaded successfully and generate predictions.

## 8. Backend Development – Initial Setup

- Installed and configured FastAPI and Uvicorn in the project virtual environment.
- Created the initial FastAPI application (`backend/main.py`).
- Implemented the following API endpoints:
  - GET `/` – Welcome endpoint.
  - GET `/health` – Backend health check.
  - POST `/predict` – Student final-grade prediction.
- Implemented automatic model selection based on the availability of previous grades.
- Successfully started the local backend server.
- Verified that both saved ML models load successfully during application startup.

### Current Backend Status

- FastAPI server starts successfully.
- Both saved ML models load without errors.
- API endpoint testing and prediction verification are pending.

## 9. Upcoming Development

- [ ] Test all FastAPI endpoints.
- [ ] Verify predictions using actual student records.
- [ ] Test both model-selection pathways.
- [ ] Complete backend development.
- [ ] Develop the frontend dashboard using Streamlit.
- [ ] Integrate the frontend with the FastAPI backend.
- [ ] Implement student academic risk categorization.
- [ ] Integrate explainable AI.
- [ ] Develop personalized improvement recommendations.
- [ ] Perform application-level testing.
- [ ] Complete project documentation and final deployment.

---

*This document will be updated as development progresses.*


