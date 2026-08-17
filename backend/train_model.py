"""
train_model.py
---------------
This is the MAIN training script for the Employee Salary Prediction
project.

What it does, step by step:
    1. Load the dataset from data/employee_salary_data.csv
    2. Explore it briefly (shape, missing values)
    3. Split it into features (X) and target (y)
    4. Split into training and testing sets
    5. Build a preprocessing + model Pipeline
    6. Train a Linear Regression model
    7. Train a Random Forest Regressor model
    8. Evaluate both models using MAE, MSE, RMSE and R2 Score
    9. Compare the two models and pick the better one
    10. Save the best model to models/salary_prediction_model.pkl

Run this file from the project root folder:

    python backend/train_model.py
"""

import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# Allow this script to import preprocessing.py when run directly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocessing import FEATURE_COLUMNS, TARGET_COLUMN, build_preprocessor

# ------------------------------------------------------------------
# Paths (relative to project root, so they work on any machine)
# ------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "employee_salary_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "salary_prediction_model.pkl")

RANDOM_STATE = 42  # fixed seed -> reproducible results


def load_dataset(path: str) -> pd.DataFrame:
    """Load the CSV dataset and stop with a clear message if it's missing."""
    if not os.path.exists(path):
        print("ERROR: Dataset file not found at:", path)
        print("Please run 'python backend/generate_dataset.py' first.")
        sys.exit(1)

    df = pd.read_csv(path)
    return df


def explore_dataset(df: pd.DataFrame) -> None:
    """Print a quick summary of the dataset."""
    print("=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print("\nMissing values per column:")
    print(df.isnull().sum())
    print("\nBasic statistics:")
    print(df.describe(include="all").transpose())
    print()


def evaluate_model(name: str, y_true, y_pred) -> dict:
    """Calculate MAE, MSE, RMSE and R2 Score for a model's predictions."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    print(f"\n--- {name} Evaluation ---")
    print(f"MAE  (Mean Absolute Error):     {mae:,.2f}")
    print(f"MSE  (Mean Squared Error):      {mse:,.2f}")
    print(f"RMSE (Root Mean Squared Error): {rmse:,.2f}")
    print(f"R2 Score:                       {r2:.4f}")

    return {"name": name, "mae": mae, "mse": mse, "rmse": rmse, "r2": r2}


def main():
    # 1. Load dataset
    df = load_dataset(DATA_PATH)

    # 2. Explore dataset
    explore_dataset(df)

    # 3. Handle missing values (if any). Our synthetic dataset should
    #    not have missing values, but we handle it anyway for safety.
    if df.isnull().sum().sum() > 0:
        print("Missing values found. Filling numeric columns with median")
        df = df.fillna(df.median(numeric_only=True))

    # 4. Separate features (X) and target (y)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    # 5. Split into training and testing sets (80% train, 20% test)
    #    This split happens BEFORE any preprocessing is "fitted", so
    #    there is no data leakage from the test set into training.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"Training samples: {len(X_train)}  |  Testing samples: {len(X_test)}")

    results = []
    trained_pipelines = {}

    # ----------------------------------------------------------------
    # 6. Train Linear Regression
    # ----------------------------------------------------------------
    linear_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("regressor", LinearRegression()),
        ]
    )
    linear_pipeline.fit(X_train, y_train)
    linear_preds = linear_pipeline.predict(X_test)
    results.append(evaluate_model("Linear Regression", y_test, linear_preds))
    trained_pipelines["Linear Regression"] = linear_pipeline

    # ----------------------------------------------------------------
    # 7. Train Random Forest Regressor
    # ----------------------------------------------------------------
    forest_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=200,
                    max_depth=10,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    forest_pipeline.fit(X_train, y_train)
    forest_preds = forest_pipeline.predict(X_test)
    results.append(evaluate_model("Random Forest Regressor", y_test, forest_preds))
    trained_pipelines["Random Forest Regressor"] = forest_pipeline

    # ----------------------------------------------------------------
    # 8. Compare models and select the best one (highest R2 Score)
    # ----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    comparison_df = pd.DataFrame(results)
    print(comparison_df.to_string(index=False))

    best_result = max(results, key=lambda r: r["r2"])
    best_name = best_result["name"]
    best_pipeline = trained_pipelines[best_name]

    print(f"\nBest model selected: {best_name} (R2 Score = {best_result['r2']:.4f})")

    # ----------------------------------------------------------------
    # 9. Save the best trained pipeline (preprocessing + model together)
    # ----------------------------------------------------------------
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(
        {
            "pipeline": best_pipeline,
            "model_name": best_name,
            "feature_columns": FEATURE_COLUMNS,
            "metrics": best_result,
        },
        MODEL_PATH,
    )
    print(f"\nModel saved to: {MODEL_PATH}")
    print("\nTraining complete. You can now run the Streamlit app:")
    print("    streamlit run frontend/app.py")


if __name__ == "__main__":
    main()
