"""
app.py
------
Streamlit frontend for the Employee Salary Prediction project.

Run this file from the project root with:

    streamlit run frontend/app.py

It provides:
    - Input form for employee details
    - A "Predict Salary" button that calls the trained ML model
    - A small analytics dashboard with charts based on the training data
"""

import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

# ------------------------------------------------------------------
# Make sure we can import backend/predict.py regardless of the folder
# Streamlit is launched from.
# ------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND_DIR = os.path.join(BASE_DIR, "backend")
sys.path.append(BACKEND_DIR)

from predict import InvalidInputError, ModelNotFoundError, predict_salary  # noqa: E402

DATA_PATH = os.path.join(BASE_DIR, "data", "employee_salary_data.csv")

# ------------------------------------------------------------------
# Page configuration
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Employee Salary Prediction",
    page_icon="💼",
    layout="wide",
)

st.title("💼 Employee Salary Prediction")
st.markdown("##### Machine Learning Based Salary Estimation")
st.markdown("---")


# ------------------------------------------------------------------
# Helper: load dataset for the analytics dashboard (cached for speed)
# ------------------------------------------------------------------
@st.cache_data
def load_data():
    if not os.path.exists(DATA_PATH):
        return None
    return pd.read_csv(DATA_PATH)


def format_inr(amount: float) -> str:
    """Format a number in the Indian numbering system, e.g. 7,25,000."""
    amount = int(round(amount))
    s = str(amount)
    if len(s) <= 3:
        return s
    last_three = s[-3:]
    rest = s[:-3]
    parts = []
    while len(rest) > 2:
        parts.insert(0, rest[-2:])
        rest = rest[:-2]
    if rest:
        parts.insert(0, rest)
    return ",".join(parts) + "," + last_three


df = load_data()

tab_predict, tab_dashboard = st.tabs(["🔮 Predict Salary", "📊 Analytics Dashboard"])

# ==================================================================
# TAB 1: PREDICTION
# ==================================================================
with tab_predict:
    st.subheader("Enter Employee Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", min_value=18, max_value=65, value=28, step=1)
        gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        education_level = st.selectbox(
            "Education Level", ["12th", "Diploma", "Bachelor's", "Master's", "PhD"]
        )

    with col2:
        job_role = st.selectbox(
            "Job Role",
            [
                "Data Analyst",
                "Data Scientist",
                "Software Developer",
                "ML Engineer",
                "Business Analyst",
                "HR Executive",
                "Project Manager",
                "Software Tester",
                "Database Administrator",
                "Web Developer",
            ],
        )
        department = st.selectbox(
            "Department",
            ["IT", "Data Science", "HR", "Finance", "Marketing", "Operations"],
        )
        location = st.selectbox(
            "Location",
            [
                "Mumbai",
                "Pune",
                "Nagpur",
                "Nashik",
                "Bangalore",
                "Hyderabad",
                "Delhi",
                "Chennai",
            ],
        )

    with col3:
        years_experience = st.number_input(
            "Years of Experience", min_value=0, max_value=45, value=3, step=1
        )
        performance_rating = st.selectbox("Performance Rating", [1, 2, 3, 4, 5], index=2)
        previous_salary = st.number_input(
            "Previous Salary (₹ per year)",
            min_value=0,
            value=400000,
            step=10000,
        )

    st.markdown("")
    predict_clicked = st.button("🔮 Predict Salary", type="primary", use_container_width=True)

    if predict_clicked:
        employee = {
            "Age": age,
            "Gender": gender,
            "Education_Level": education_level,
            "Job_Role": job_role,
            "Years_of_Experience": years_experience,
            "Department": department,
            "Location": location,
            "Performance_Rating": performance_rating,
            "Previous_Salary": previous_salary,
        }

        try:
            predicted_salary = predict_salary(employee)
            lpa = predicted_salary / 100000  # Lakhs Per Annum

            st.markdown("### Predicted Annual Salary")
            st.success(f"₹ {lpa:.2f} LPA")
            st.markdown(f"**Predicted Salary: ₹{format_inr(predicted_salary)} per year**")

            st.caption(
                "Prediction is based on the trained dataset and is intended "
                "for educational purposes."
            )

        except ModelNotFoundError as e:
            st.error(f"Model Error: {e}")
        except InvalidInputError as e:
            st.warning(f"Invalid Input: {e}")
        except Exception as e:  # pragma: no cover - safety net
            st.error(f"Something went wrong while predicting salary: {e}")

# ==================================================================
# TAB 2: ANALYTICS DASHBOARD
# ==================================================================
with tab_dashboard:
    st.subheader("Dataset Analytics")

    if df is None:
        st.error(
            "Dataset not found. Please run 'python backend/generate_dataset.py' "
            "to generate data/employee_salary_data.csv."
        )
    else:
        # ---------------- Summary metrics ----------------
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Employees", f"{len(df):,}")
        c2.metric("Average Salary", f"₹{format_inr(df['Salary'].mean())}")
        c3.metric("Maximum Salary", f"₹{format_inr(df['Salary'].max())}")
        c4.metric("Minimum Salary", f"₹{format_inr(df['Salary'].min())}")
        c5.metric("Average Experience", f"{df['Years_of_Experience'].mean():.1f} yrs")

        st.markdown("---")

        chart_col1, chart_col2 = st.columns(2)

        # ---------------- Salary Distribution ----------------
        with chart_col1:
            st.markdown("**Salary Distribution**")
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.histplot(df["Salary"], kde=True, color="#4C72B0", ax=ax)
            ax.set_xlabel("Salary (₹)")
            ax.set_ylabel("Number of Employees")
            st.pyplot(fig)
            plt.close(fig)

        # ---------------- Salary vs Experience ----------------
        with chart_col2:
            st.markdown("**Salary vs Experience**")
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.scatterplot(
                data=df, x="Years_of_Experience", y="Salary", alpha=0.6, ax=ax
            )
            ax.set_xlabel("Years of Experience")
            ax.set_ylabel("Salary (₹)")
            st.pyplot(fig)
            plt.close(fig)

        chart_col3, chart_col4 = st.columns(2)

        # ---------------- Average Salary by Job Role ----------------
        with chart_col3:
            st.markdown("**Average Salary by Job Role**")
            avg_by_role = (
                df.groupby("Job_Role")["Salary"].mean().sort_values(ascending=False)
            )
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.barplot(x=avg_by_role.values, y=avg_by_role.index, ax=ax, color="#55A868")
            ax.set_xlabel("Average Salary (₹)")
            ax.set_ylabel("")
            st.pyplot(fig)
            plt.close(fig)

        # ---------------- Average Salary by Education Level ----------------
        with chart_col4:
            st.markdown("**Average Salary by Education Level**")
            order = ["12th", "Diploma", "Bachelor's", "Master's", "PhD"]
            avg_by_edu = df.groupby("Education_Level")["Salary"].mean().reindex(order)
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.barplot(x=avg_by_edu.index, y=avg_by_edu.values, ax=ax, color="#C44E52")
            ax.set_xlabel("Education Level")
            ax.set_ylabel("Average Salary (₹)")
            st.pyplot(fig)
            plt.close(fig)

st.markdown("---")
st.caption(
    "Employee Salary Prediction | Machine Learning Micro Project | "
    "Built with scikit-learn and Streamlit"
)
