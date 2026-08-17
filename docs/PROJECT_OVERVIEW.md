# Project Overview

## What is this project?

**Employee Salary Prediction** is a Machine Learning web application that
estimates an employee's expected annual salary based on details such as
age, education, job role, years of experience, performance rating,
department, location and previous salary.

It is a complete, beginner-friendly ML micro project — it includes data
generation, model training, model evaluation, a prediction backend, and
an interactive Streamlit dashboard.

## Why is it useful?

Salary prediction is a very common real-world use case for Machine
Learning. Companies use similar models to:

- Benchmark salaries fairly across roles and locations
- Plan compensation budgets
- Support HR teams during hiring and appraisals

This project demonstrates, on a small scale, how such a system can be
built end-to-end — from raw data to a usable web application.

## Project Objective

Build a regression-based Machine Learning model that predicts an
employee's annual salary, compare multiple models, select the best
performing one, and serve predictions through a simple web interface.

## Technologies Used

| Purpose              | Technology                     |
|-----------------------|--------------------------------|
| Programming Language   | Python 3                      |
| Data handling          | pandas, numpy                 |
| Machine Learning       | scikit-learn                  |
| Model persistence      | joblib                        |
| Visualization          | matplotlib, seaborn           |
| Web app / frontend     | Streamlit                     |
| Notebook analysis      | Jupyter Notebook               |

## Expected Output

- A trained ML model saved as `models/salary_prediction_model.pkl`
- A Streamlit web app where a user enters employee details and receives
  a predicted annual salary (in ₹)
- An analytics dashboard showing salary trends across the dataset
- A Jupyter notebook documenting the full analysis and model comparison
