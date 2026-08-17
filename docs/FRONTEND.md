# Frontend Documentation

## What is Streamlit?

Streamlit is a Python library that lets you build interactive web
applications using only Python — no HTML, CSS or JavaScript required.
Every time the user interacts with a widget (like clicking a button),
Streamlit re-runs the script from top to bottom and updates the page.

## What does `app.py` do?

`frontend/app.py` is the entire frontend of this project. It is
organized into two tabs:

1. **Predict Salary** — the input form and prediction result
2. **Analytics Dashboard** — dataset statistics and charts

## Input Fields

The prediction tab collects the following details using Streamlit
widgets (`st.number_input`, `st.selectbox`):

- Age
- Gender
- Education Level
- Job Role
- Years of Experience
- Department
- Location
- Performance Rating
- Previous Salary

These fields are arranged in three columns for a clean, compact layout.

## Predict Button

The **"Predict Salary"** button (`st.button`) triggers the prediction
logic only when clicked. When pressed:

1. All the input values are collected into a Python dictionary.
2. The dictionary is passed to `predict_salary()` from
   `backend/predict.py`.
3. The result is displayed using `st.success()` in both LPA format
   (e.g. ₹7.25 LPA) and full Indian Rupee format
   (e.g. ₹7,25,000 per year).
4. If something goes wrong (invalid input or missing model), a clear
   error/warning message is shown instead of crashing the app.

## Dashboard

The **Analytics Dashboard** tab reads `data/employee_salary_data.csv`
directly (using `st.cache_data` so it only loads once) and displays:

- Key metrics: Total Employees, Average Salary, Maximum Salary,
  Minimum Salary, Average Experience
- Four charts: Salary Distribution, Salary vs Experience, Average
  Salary by Job Role, Average Salary by Education Level

## Charts

Charts are built with `matplotlib` and `seaborn`, then displayed inside
Streamlit using `st.pyplot(fig)`.

## How the Frontend Communicates with the Model

The frontend NEVER talks to the model file directly. It always goes
through `backend/predict.py`, which is responsible for loading the
model and running predictions. This keeps the frontend simple and keeps
all ML logic in one place (see `docs/BACKEND.md`).
