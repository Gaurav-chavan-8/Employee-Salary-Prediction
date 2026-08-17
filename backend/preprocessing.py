"""
preprocessing.py
-----------------
This file defines HOW the raw employee data is converted into numbers
that a Machine Learning model can understand.

It is imported by BOTH:
    - train_model.py   (while training the model)
    - predict.py        (while making a new prediction)

This guarantees that training and prediction always use the EXACT SAME
preprocessing steps, which avoids a common ML bug called
"training/serving skew".
"""

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ------------------------------------------------------------------
# Column groups
# ------------------------------------------------------------------

# Numeric columns are scaled (mean = 0, std = 1) so that all numbers
# are on a similar scale. This mainly helps Linear Regression.
NUMERIC_FEATURES = [
    "Age",
    "Years_of_Experience",
    "Performance_Rating",
    "Previous_Salary",
]

# Categorical (text) columns are converted into 0/1 columns using
# One-Hot Encoding, since ML models cannot understand raw text.
CATEGORICAL_FEATURES = [
    "Gender",
    "Education_Level",
    "Job_Role",
    "Department",
    "Location",
]

# The final list of columns the model expects as input, in this order.
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# The column we are trying to predict.
TARGET_COLUMN = "Salary"


def build_preprocessor() -> ColumnTransformer:
    """
    Builds and returns a scikit-learn ColumnTransformer that:
      - scales numeric columns
      - one-hot encodes categorical columns

    Using a ColumnTransformer (instead of manually encoding columns)
    keeps preprocessing consistent and avoids data leakage, because it
    is fitted ONLY on the training data.
    """

    numeric_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )

    return preprocessor
