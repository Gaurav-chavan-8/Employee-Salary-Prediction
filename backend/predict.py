"""
predict.py
----------
This file loads the trained model (saved by train_model.py) and uses it
to predict the salary of a NEW employee based on their details.

It is used by the Streamlit frontend (frontend/app.py), but you can
also run this file directly to test a single prediction from the
command line.
"""

import os
import sys

import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "salary_prediction_model.pkl")


class ModelNotFoundError(Exception):
    """Raised when the trained model file cannot be found."""
    pass


class InvalidInputError(Exception):
    """Raised when the employee details given for prediction are invalid."""
    pass


def load_model():
    """
    Loads the trained pipeline (preprocessing + model) that was saved
    by backend/train_model.py.
    """
    if not os.path.exists(MODEL_PATH):
        raise ModelNotFoundError(
            "Trained model not found. Please run "
            "'python backend/train_model.py' first to train and save the model."
        )

    saved_data = joblib.load(MODEL_PATH)
    return saved_data


def validate_inputs(employee: dict) -> None:
    """
    Performs simple, user-friendly validation on the employee details
    before they are sent to the model.
    """
    if employee["Age"] is None or employee["Age"] < 18 or employee["Age"] > 65:
        raise InvalidInputError("Age must be between 18 and 65.")

    if employee["Years_of_Experience"] is None or employee["Years_of_Experience"] < 0:
        raise InvalidInputError("Years of Experience cannot be negative.")

    if employee["Years_of_Experience"] > (employee["Age"] - 18):
        raise InvalidInputError(
            "Years of Experience is not realistic compared to Age."
        )

    if employee["Previous_Salary"] is None or employee["Previous_Salary"] < 0:
        raise InvalidInputError("Previous Salary cannot be negative.")

    if employee["Performance_Rating"] not in [1, 2, 3, 4, 5]:
        raise InvalidInputError("Performance Rating must be between 1 and 5.")


def predict_salary(employee: dict) -> float:
    """
    Predicts the annual salary for a single employee.

    Parameters
    ----------
    employee : dict
        A dictionary containing the following keys:
        Age, Gender, Education_Level, Job_Role, Years_of_Experience,
        Department, Location, Performance_Rating, Previous_Salary

    Returns
    -------
    float
        The predicted annual salary.
    """
    validate_inputs(employee)

    saved_data = load_model()
    pipeline = saved_data["pipeline"]
    feature_columns = saved_data["feature_columns"]

    # Build a single-row DataFrame in the exact column order the model expects
    input_df = pd.DataFrame([employee])[feature_columns]

    prediction = pipeline.predict(input_df)[0]

    # Salary cannot be negative
    prediction = max(prediction, 0)

    return round(float(prediction), 2)


if __name__ == "__main__":
    # Simple manual test when running: python backend/predict.py
    sample_employee = {
        "Age": 29,
        "Gender": "Female",
        "Education_Level": "Master's",
        "Job_Role": "Data Scientist",
        "Years_of_Experience": 5,
        "Department": "Data Science",
        "Location": "Bangalore",
        "Performance_Rating": 4,
        "Previous_Salary": 650000,
    }

    try:
        result = predict_salary(sample_employee)
        print(f"Predicted Annual Salary: Rs. {result:,.2f}")
    except (ModelNotFoundError, InvalidInputError) as e:
        print("Error:", e)
