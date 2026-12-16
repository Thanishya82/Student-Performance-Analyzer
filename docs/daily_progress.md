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
- Verified that the saved models could be loaded successfully and generate predictions.

## 8. Backend Development Using FastAPI

- Installed and configured FastAPI and Uvicorn in the project virtual environment.
- Created the FastAPI application (`backend/main.py`).
- Implemented the following API endpoints:
  - GET `/` – Welcome endpoint.
  - GET `/health` – Backend health check.
  - POST `/predict` – Accepts student information and returns the predicted final grade.
- Implemented automatic model selection based on the availability of previous grades:
  - Uses the model with previous grades when both G1 and G2 are provided.
  - Uses the model without previous grades when both are omitted.
  - Rejects requests when only one previous grade is provided.
- Integrated the saved Random Forest models with the prediction endpoint.
- Implemented input validation for:
  - Missing required fields.
  - Null values.
  - Empty and whitespace-only values.
  - Invalid categorical values.
  - Numeric values outside permitted ranges.
- Added appropriate error handling and validation messages.
- Successfully started the local FastAPI server and verified that both saved models load correctly.

### Current Backend Status

- FastAPI server starts successfully.
- Both saved ML models load without errors.
- All implemented API endpoints have been tested.
- Both prediction pathways have been verified.

## 9. API Testing and Validation

- Tested the API endpoints using FastAPI Swagger UI (`/docs`).
- Verified predictions using both model configurations:
  - With previous grades (G1 and G2).
  - Without previous grades.
- Tested different G1 and G2 combinations and verified that predictions were returned.
- Tested missing required input fields.
- Tested null values and empty categorical inputs.
- Tested whitespace-only values.
- Tested invalid categorical values, including an invalid school value (`AB`).
- Verified that the API displays the allowed categorical values when invalid inputs are supplied.
- Tested numeric values outside the permitted ranges, including negative absences.
- Verified that providing only G1 or only G2 returns the appropriate validation error.
- Confirmed that all executed API test cases passed.
- Created `docs/api_testing.md` to document the test cases, expected results, actual results, and testing status.

## 10. Frontend Development Using Streamlit

- Installed and verified Streamlit and Requests in the project virtual environment.
- Created the frontend application file (`frontend/app.py`).
- Developed the initial student information input interface using Streamlit.
- Organised the interface into the following sections:
  - Student Information
  - Academic Information
  - Family and Lifestyle Information
  - Support and Activities
  - Previous Grades
- Added input controls such as dropdown menus, number inputs, and checkboxes.
- Implemented an optional input mechanism for G1 and G2.
- Added a prediction button to collect student information and send it to the FastAPI prediction endpoint.
- Implemented basic API response handling to display predicted grades and error messages.
- Successfully launched the Streamlit frontend locally.
- Started the FastAPI backend and Streamlit frontend simultaneously using separate terminals.

### Current Frontend Status

- Initial Streamlit interface has been created.
- Frontend application launches successfully.
- FastAPI backend and Streamlit frontend can run simultaneously.
- End-to-end prediction testing through the frontend is pending.

## 11. Upcoming Development

- [ ] Test the complete frontend-to-backend prediction workflow.
- [ ] Verify predictions through Streamlit with and without previous grades.
- [ ] Improve the frontend layout, styling, and user experience.
- [ ] Develop student academic risk categorization.
- [ ] Implement explainable AI to provide insights into prediction results.
- [ ] Develop personalized student improvement recommendations.
- [ ] Explore database integration for storing and managing student records.
- [ ] Perform complete application-level testing.
- [ ] Update project documentation.
- [ ] Prepare the application for deployment.

---

*This document will be updated as development progresses.*
