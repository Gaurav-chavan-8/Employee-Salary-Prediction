# 💼 Employee Salary Prediction

A beginner-friendly, end-to-end Machine Learning micro project that
predicts an employee's expected annual salary based on their details,
using regression models and an interactive Streamlit web app.

## 📋 Description

This project generates a realistic synthetic dataset of 1000 employee
records, trains and compares two regression models (Linear Regression
and Random Forest Regressor), selects the best-performing model, and
serves predictions through a clean Streamlit dashboard — complete with
an analytics section and charts.

## ✨ Features

- Synthetic dataset generator (1000 realistic employee records)
- Full ML pipeline: preprocessing → training → evaluation → model
  selection
- Model comparison using MAE, MSE, RMSE and R2 Score
- Trained model saved and reused (no retraining needed to predict)
- Interactive Streamlit web app with input form and instant prediction
- Salary shown in Indian Rupee format (LPA + full ₹ format)
- Analytics dashboard with key metrics and 4 charts
- Input validation with friendly error messages
- Beginner-friendly Jupyter notebook covering the full analysis
- Complete documentation in the `docs/` folder

## 🛠️ Technologies

- Python 3
- pandas, numpy
- scikit-learn
- matplotlib, seaborn
- joblib
- Streamlit
- Jupyter Notebook

## 📊 Dataset Information

- **1000 rows**, 11 columns (`data/employee_salary_data.csv`)
- Columns: Employee_ID, Age, Gender, Education_Level, Job_Role,
  Years_of_Experience, Department, Location, Performance_Rating,
  Previous_Salary, Salary
- Salary is generated using a realistic formula (education, role,
  experience, performance, department, location) plus random noise —
  full details in `docs/DATASET.md`

## 🤖 Machine Learning Models

| Model                    | Purpose                                             |
|---------------------------|------------------------------------------------------|
| Linear Regression          | Simple, interpretable baseline model                |
| Random Forest Regressor    | Captures non-linear relationships between features   |

Both models are trained and evaluated in `backend/train_model.py`; the
one with the higher R2 Score is automatically saved as the final model.

## 📁 Project Structure

```
Employee-Salary-Prediction/
│
├── data/
│   └── employee_salary_data.csv
│
├── models/
│   └── salary_prediction_model.pkl
│
├── notebooks/
│   └── salary_prediction_analysis.ipynb
│
├── backend/
│   ├── generate_dataset.py
│   ├── train_model.py
│   ├── predict.py
│   └── preprocessing.py
│
├── frontend/
│   └── app.py
│
├── docs/
│   ├── PROJECT_OVERVIEW.md
│   ├── HOW_IT_WORKS.md
│   ├── FRONTEND.md
│   ├── BACKEND.md
│   ├── ML_MODEL.md
│   ├── DATASET.md
│   ├── PROJECT_FLOW.md
│   ├── INSTALLATION.md
│   └── VIVA_QUESTIONS.md
│
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation

See `docs/INSTALLATION.md` for full details. Quick version:

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## ▶️ How to Run

```
python backend/train_model.py
streamlit run frontend/app.py
```

## 📸 Screenshots

*(Add screenshots of the Streamlit app here after running it locally.)*

`screenshots/prediction_tab.png`
`screenshots/dashboard_tab.png`

## 🚀 Future Improvements

- Add more advanced models (e.g. Gradient Boosting, XGBoost)
- Hyperparameter tuning with GridSearchCV
- Deploy the app publicly (e.g. Streamlit Community Cloud)
- Add authentication for HR-only access
- Collect real-world (anonymized) salary data for better accuracy
- Add explainability (e.g. SHAP values) to show why a salary was
  predicted

## 👤 Author

Machine Learning Micro Project — built for educational purposes.

---

## HOW TO RUN

Run these exact commands from the project root in VS Code's terminal:

```
cd "Employee-Salary-Prediction"
pip install pandas numpy scikit-learn matplotlib seaborn joblib streamlit
python backend/train_model.py
streamlit run frontend/app.py
