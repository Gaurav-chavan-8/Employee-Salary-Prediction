# Installation Guide (Windows + VS Code)

Follow these steps exactly, in order, from the **project root folder**
(`Employee-Salary-Prediction/`).

## 1. Open the Project in VS Code

- Open VS Code
- File → Open Folder → select the `Employee-Salary-Prediction` folder
- Open a new terminal: Terminal → New Terminal (it should already be
  pointed at the project root folder)

## 2. Create a Virtual Environment

```
python -m venv venv
```

## 3. Activate the Virtual Environment

```
venv\Scripts\activate
```

> If you see an execution policy error in PowerShell, run VS Code's
> terminal as Command Prompt instead, or run this once in PowerShell
> (as your normal user, not admin):
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

You should now see `(venv)` at the start of your terminal prompt.

## 4. Install Required Libraries

```
pip install -r requirements.txt
```

## 5. Generate the Dataset (Optional — CSV is already included)

The dataset is already included at `data/employee_salary_data.csv`. If
you ever want to regenerate it (it will produce the exact same 1000
rows, since the random seed is fixed):

```
python backend/generate_dataset.py
```

## 6. Train the Model

This trains both models, evaluates them, and saves the best one:

```
python backend/train_model.py
```

You should see evaluation metrics printed in the terminal, and a new
file created at `models/salary_prediction_model.pkl`.

## 7. Run the Streamlit Web App

```
streamlit run frontend/app.py
```

This will automatically open the app in your browser
(usually at `http://localhost:8501`). If it doesn't open automatically,
copy the URL shown in the terminal into your browser.

## 8. (Optional) Explore the Jupyter Notebook

If you have the Jupyter extension installed in VS Code, open
`notebooks/salary_prediction_analysis.ipynb` and click "Run All" to see
the full step-by-step analysis.

---

All commands above are run from the **project root folder** and use
relative paths, so they will work correctly on any Windows machine.
