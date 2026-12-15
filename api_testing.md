# API Testing – EduPulse

## 1. Objective

To verify the FastAPI backend prediction endpoint, model selection logic, and input validation.

## 2. Testing Environment

- Framework: FastAPI
- Testing Interface: Swagger UI (`/docs`)
- Endpoint: `POST /predict`
- Dataset: UCI Student Performance Mathematics Dataset

## 3. Test Cases and Results

| Test Case | Description | Expected Result | Actual Result | Status |
|---|---|---|---|---|
| TC01 | Valid input with G1 and G2 | Predict final grade using the model with previous grades | Prediction returned successfully | Passed |
| TC02 | Valid input without G1 and G2 | Predict using the model without previous grades | Prediction returned successfully | Passed |
| TC03 | Change previous grade values | Prediction should reflect the supplied input | Different predictions returned | Passed |
| TC04 | Missing required field (age) | Display missing field error | Correct error displayed | Passed |
| TC05 | Empty categorical value | Display empty value error | Correct error displayed | Passed |
| TC06 | Null numeric value | Display missing value error | Correct error displayed | Passed |
| TC07 | Invalid numeric range | Display validation error | Correct error displayed | Passed |
| TC08 | Negative absences | Reject invalid numeric value | Correct error displayed | Passed |
| TC09 | Only G1 provided, G2 omitted | Display incomplete previous grades error | Correct error displayed | Passed |
| TC10 | Only G2 provided, G1 omitted | Display incomplete previous grades error | Correct error displayed | Passed |
| TC11 | Invalid school category (`AB`) | Reject invalid category and show allowed values | Invalid category error displayed | Passed |

## 4. Conclusion

The initial API testing confirmed that the prediction endpoint supports both model pathways and validates required inputs, previous-grade combinations, categorical values, and numeric ranges.

Further testing will be carried out as frontend integration progresses.
