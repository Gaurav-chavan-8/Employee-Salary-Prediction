# How It Works

This document explains the complete flow of the application in simple
language — from the moment a user enters their details, to the moment
they see a predicted salary.

## The Complete Flow

```
User Input
   ↓
Frontend (Streamlit - frontend/app.py)
   ↓
Backend (backend/predict.py)
   ↓
Preprocessing (backend/preprocessing.py)
   ↓
ML Model (models/salary_prediction_model.pkl)
   ↓
Prediction (predicted salary number)
   ↓
Frontend Result (shown to the user)
```

## Step-by-Step Explanation

### 1. User Input
The user opens the Streamlit app in their browser and fills in a form:
Age, Gender, Education Level, Job Role, Years of Experience, Department,
Location, Performance Rating and Previous Salary. Then they click
**"Predict Salary"**.

### 2. Frontend
`frontend/app.py` collects all the form values into a Python dictionary
representing one employee, and passes it to the backend's `predict_salary()`
function.

### 3. Backend
`backend/predict.py` receives the employee dictionary. It first validates
the inputs (for example, age must be reasonable, experience cannot be
negative). If everything looks fine, it loads the trained model file.

### 4. Preprocessing
Before the raw employee dictionary can be understood by the ML model, it
must be converted into numbers. The SAME preprocessing steps that were
used during training (defined in `backend/preprocessing.py`) are applied
again here — numeric columns are scaled, and categorical columns (like
Job Role or Location) are one-hot encoded. This consistency is critical;
it is enforced automatically because the preprocessing and the model are
saved together inside one scikit-learn `Pipeline`.

### 5. ML Model
The preprocessed, numeric employee data is passed into the trained
regression model (`models/salary_prediction_model.pkl`), which was
selected as the best-performing model during training (see
`docs/ML_MODEL.md`).

### 6. Prediction
The model outputs a single number — the predicted annual salary.

### 7. Frontend Result
`frontend/app.py` receives this number back from `predict_salary()`,
formats it in Indian Rupee style (e.g. ₹7,25,000), and displays it
clearly on the screen along with the LPA (Lakhs Per Annum) format.
