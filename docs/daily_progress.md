
# EduPulse – Development Progress

This document tracks the development, completed features, experiments and upcoming tasks of EduPulse.

## 1. Project Setup
- Created the GitHub repository.
- Established the project folder structure.
- Created a Python virtual environment.
- Installed the required dependencies.

## 2. Dataset Exploration
- Selected the UCI Student Performance dataset.
- Explored Mathematics and Portuguese datasets.
- Analysed numerical and categorical features.
- Checked missing values and duplicate records.
- Generated exploratory visualizations.

## 3. Data Preparation
- Selected the Mathematics dataset for the initial ML experiment.
- Defined G3 as the target variable.
- Created two feature configurations:
  - With previous grades (G1 and G2).
  - Without previous grades (G1 and G2).
- Applied One-Hot Encoding to categorical features.
- Split the data into training and testing sets (80:20).

## 4. Machine Learning Model Development
- Implemented Linear Regression.
- Implemented Decision Tree Regressor.
- Implemented Random Forest Regressor.
- Evaluated models using MAE, RMSE and R².

### Current Best Results

Random Forest – With Previous Grades:
- MAE: 1.188
- RMSE: 2.007
- R²: 0.804

Random Forest – Without Previous Grades:
- MAE: 2.994
- RMSE: 3.748
- R²: 0.315

Random Forest currently performs best among the three tested algorithms.

## 5. Upcoming Development
- [ ] Feature importance analysis
- [ ] Explainable AI integration
- [ ] Student academic risk categorization
- [ ] Personalized improvement recommendations
- [ ] Backend development
- [ ] Frontend dashboard
- [ ] Testing and final deployment

*This document will be updated as development progresses.*

