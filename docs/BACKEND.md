# Backend Documentation

The backend consists of three Python files inside the `backend/` folder.
Each file has one clear responsibility.

## `backend/preprocessing.py`

Defines HOW raw employee data is converted into numbers the model can
use. It builds a scikit-learn `ColumnTransformer` that:

- Scales numeric columns (Age, Years_of_Experience, Performance_Rating,
  Previous_Salary) using `StandardScaler`
- One-hot encodes categorical columns (Gender, Education_Level,
  Job_Role, Department, Location) using `OneHotEncoder`

This file is imported by both `train_model.py` and `predict.py`, so
training and prediction always use identical preprocessing rules — this
prevents a common bug called "training/serving skew".

## `backend/train_model.py`

The main training script. Responsibilities:

1. Load `data/employee_salary_data.csv`
2. Explore the dataset (shape, missing values, basic statistics)
3. Handle any missing values (safety check)
4. Split data into features (X) and target (y)
5. Split into training (80%) and testing (20%) sets
6. Train a **Linear Regression** pipeline
7. Train a **Random Forest Regressor** pipeline
8. Evaluate both using MAE, MSE, RMSE and R2 Score
9. Compare both models and pick the one with the higher R2 Score
10. Save the winning pipeline (preprocessing + model together) to
    `models/salary_prediction_model.pkl` using `joblib`

Run it with:

```
python backend/train_model.py
```

## `backend/predict.py`

Responsible for making predictions using the saved model. It:

- Loads `models/salary_prediction_model.pkl`
- Validates the employee details it receives (age range, non-negative
  experience/salary, valid performance rating, etc.)
- Wraps the employee details into a single-row pandas DataFrame in the
  exact column order the model expects
- Returns the predicted salary as a plain float

It also raises two custom, easy-to-understand exceptions:

- `ModelNotFoundError` — raised if the `.pkl` file does not exist yet
  (the user needs to run `train_model.py` first)
- `InvalidInputError` — raised if the employee details fail validation

## Model Loading

The model is saved as a **dictionary** containing:

```python
{
    "pipeline": <trained scikit-learn Pipeline>,
    "model_name": "Linear Regression" or "Random Forest Regressor",
    "feature_columns": [...],
    "metrics": {...}
}
```

Saving the pipeline (preprocessing + model combined) instead of a bare
model guarantees that predictions always use the correct preprocessing,
with no risk of mismatched columns or forgotten scaling steps.

## Prediction Process (Summary)

```
Employee details (dict)
    → validate_inputs()
    → load_model()
    → build single-row DataFrame
    → pipeline.predict()
    → predicted salary (float)
```
