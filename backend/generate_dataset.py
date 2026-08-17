"""
generate_dataset.py
--------------------
This script generates a realistic SYNTHETIC dataset of 1000 employee
records and saves it as data/employee_salary_data.csv.

The salary is NOT random. It is calculated using a formula that depends
on education, job role, years of experience, performance rating,
previous salary, department and location, plus a small amount of random
noise so the data feels realistic (and so the ML model does not get an
artificially perfect accuracy).

Run this file from the project root folder:

    python backend/generate_dataset.py
"""

import os
import numpy as np
import pandas as pd

# Fixed seed -> same dataset every time we run this script (reproducible)
np.random.seed(42)

NUM_RECORDS = 1000

# ------------------------------------------------------------------
# 1. Define possible categorical values
# ------------------------------------------------------------------
genders = ["Male", "Female", "Other"]
gender_weights = [0.55, 0.42, 0.03]

education_levels = ["12th", "Diploma", "Bachelor's", "Master's", "PhD"]
education_weights = [0.10, 0.15, 0.45, 0.25, 0.05]

job_roles = [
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
]

departments = ["IT", "Data Science", "HR", "Finance", "Marketing", "Operations"]

locations = [
    "Mumbai",
    "Pune",
    "Nagpur",
    "Nashik",
    "Bangalore",
    "Hyderabad",
    "Delhi",
    "Chennai",
]

performance_ratings = [1, 2, 3, 4, 5]
performance_weights = [0.05, 0.15, 0.40, 0.30, 0.10]

# ------------------------------------------------------------------
# 2. Base salary contribution (in INR per year) for each category.
#    These numbers loosely reflect the Indian IT/corporate job market
#    and are used ONLY to build a realistic synthetic relationship.
# ------------------------------------------------------------------
education_base = {
    "12th": 180000,
    "Diploma": 240000,
    "Bachelor's": 350000,
    "Master's": 480000,
    "PhD": 650000,
}

job_role_base = {
    "Data Analyst": 450000,
    "Data Scientist": 750000,
    "Software Developer": 550000,
    "ML Engineer": 800000,
    "Business Analyst": 480000,
    "HR Executive": 350000,
    "Project Manager": 700000,
    "Software Tester": 400000,
    "Database Administrator": 500000,
    "Web Developer": 420000,
}

department_multiplier = {
    "IT": 1.05,
    "Data Science": 1.15,
    "HR": 0.90,
    "Finance": 1.00,
    "Marketing": 0.95,
    "Operations": 0.92,
}

location_multiplier = {
    "Mumbai": 1.15,
    "Bangalore": 1.20,
    "Pune": 1.05,
    "Hyderabad": 1.08,
    "Delhi": 1.10,
    "Chennai": 1.02,
    "Nagpur": 0.85,
    "Nashik": 0.82,
}

# ------------------------------------------------------------------
# 3. Generate each column
# ------------------------------------------------------------------
employee_ids = [f"EMP{str(i).zfill(4)}" for i in range(1, NUM_RECORDS + 1)]

ages = np.random.randint(21, 60, size=NUM_RECORDS)

genders_col = np.random.choice(genders, size=NUM_RECORDS, p=gender_weights)

education_col = np.random.choice(
    education_levels, size=NUM_RECORDS, p=education_weights
)

job_role_col = np.random.choice(job_roles, size=NUM_RECORDS)

department_col = np.random.choice(departments, size=NUM_RECORDS)

location_col = np.random.choice(locations, size=NUM_RECORDS)

performance_col = np.random.choice(
    performance_ratings, size=NUM_RECORDS, p=performance_weights
)

# Years of experience is loosely related to age (cannot exceed age - 20)
years_experience = []
for age in ages:
    max_exp = max(age - 21, 0)
    exp = np.random.randint(0, max_exp + 1)
    years_experience.append(min(exp, 35))
years_experience = np.array(years_experience)

# ------------------------------------------------------------------
# 4. Calculate Previous_Salary and Salary using the base values above
#    plus experience growth, performance bonus and random noise.
# ------------------------------------------------------------------
previous_salary = []
salary = []

for i in range(NUM_RECORDS):
    edu = education_col[i]
    role = job_role_col[i]
    dept = department_col[i]
    loc = location_col[i]
    perf = performance_col[i]
    exp = years_experience[i]

    # Base pay = average of education base and job role base
    base_pay = (education_base[edu] + job_role_base[role]) / 2

    # Experience adds roughly 4% growth per year of experience (compounding)
    experience_factor = (1 + 0.04) ** exp

    # Performance rating gives a bonus multiplier (rating 3 = neutral)
    performance_factor = 1 + (perf - 3) * 0.05

    # Apply department and location multipliers
    dept_factor = department_multiplier[dept]
    loc_factor = location_multiplier[loc]

    # Previous salary: slightly lower than current, before this year's hike
    prev_noise = np.random.normal(1.0, 0.05)
    prev_sal = (
        base_pay * experience_factor * performance_factor * dept_factor * loc_factor
        * 0.92 * prev_noise
    )
    prev_sal = max(prev_sal, 150000)

    # Current salary: previous salary + yearly hike (5% - 15%) + noise
    hike = np.random.uniform(0.05, 0.15)
    noise = np.random.normal(1.0, 0.06)  # +/- 6% random noise
    current_sal = prev_sal * (1 + hike) * noise

    previous_salary.append(round(prev_sal, -2))   # round to nearest 100
    salary.append(round(current_sal, -2))

previous_salary = np.array(previous_salary)
salary = np.array(salary)

# ------------------------------------------------------------------
# 5. Build the final DataFrame
# ------------------------------------------------------------------
df = pd.DataFrame(
    {
        "Employee_ID": employee_ids,
        "Age": ages,
        "Gender": genders_col,
        "Education_Level": education_col,
        "Job_Role": job_role_col,
        "Years_of_Experience": years_experience,
        "Department": department_col,
        "Location": location_col,
        "Performance_Rating": performance_col,
        "Previous_Salary": previous_salary.astype(int),
        "Salary": salary.astype(int),
    }
)

# ------------------------------------------------------------------
# 6. Save to CSV
# ------------------------------------------------------------------
# Path is relative to the project root so it works on any machine
output_dir = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "employee_salary_data.csv")

df.to_csv(output_path, index=False)

print(f"Dataset generated successfully with {len(df)} records.")
print(f"Saved to: {os.path.abspath(output_path)}")
print("\nFirst 5 rows:")
print(df.head())
