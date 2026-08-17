# Machine Learning Concepts (Beginner-Friendly)

## What is Machine Learning?

Machine Learning (ML) is a way of teaching a computer to find patterns
in data and make predictions or decisions, without being explicitly
programmed with fixed rules. Instead of writing "if experience > 5
years then salary = X", we show the model thousands of examples and let
it learn the relationship itself.

## What is Regression?

Regression is a type of ML task where the goal is to predict a
**continuous number** (like salary, price, or temperature) rather than
a category (like "spam" or "not spam", which would be classification).

## Why is Salary Prediction a Regression Problem?

Salary can take any numeric value within a range (e.g. ₹250,000 to
₹25,00,000). Since we are predicting a number, not a fixed category,
this is a regression problem.

## Linear Regression

Linear Regression tries to fit a straight-line (or hyperplane, with
many features) relationship between the input features and the target.
It assumes that increasing a feature (like experience) changes the
salary by roughly a constant amount. It is simple, fast, and easy to
interpret.

## Random Forest Regression

A Random Forest is an "ensemble" model — it builds many individual
decision trees on random subsets of the data and features, then
averages their predictions. This allows it to capture more complex,
non-linear relationships than Linear Regression, at the cost of being
less easy to interpret.

## Training Data vs Testing Data

- **Training data** is the portion of the dataset (80% in this project)
  used to teach the model the relationship between features and salary.
- **Testing data** is the remaining portion (20%) that the model never
  sees during training. It is used afterward to check how well the
  model generalizes to new, unseen employees.

## Features

Features are the input columns used to make a prediction — in this
project: Age, Gender, Education_Level, Job_Role, Years_of_Experience,
Department, Location, Performance_Rating, and Previous_Salary.

## Target Variable

The target variable is the column we are trying to predict — here, it
is **Salary**.

## Encoding

ML models only understand numbers, not text. **Encoding** converts text
categories into numbers. This project uses **One-Hot Encoding**, which
creates a separate 0/1 column for each category (e.g. a "Location_Pune"
column that is 1 if the employee is based in Pune, and 0 otherwise).

## Train/Test Split

Splitting the dataset into training and testing sets (using
`train_test_split` with `random_state=42` for reproducibility) lets us
fairly evaluate the model on data it has never seen, which is a good
estimate of how it will perform in the real world.

## MAE (Mean Absolute Error)

The average of the absolute differences between predicted and actual
salaries. Easy to interpret — a MAE of ₹40,000 means predictions are, on
average, off by ₹40,000.

## MSE (Mean Squared Error)

Similar to MAE, but the errors are squared before averaging. This
penalizes large mistakes more heavily than small ones.

## RMSE (Root Mean Squared Error)

The square root of MSE. This brings the error back to the same unit as
the target (₹), making it easier to interpret than MSE while still
penalizing large errors more than MAE does.

## R2 Score

R2 Score (also called the "coefficient of determination") tells us what
fraction of the variation in salary is explained by the model.
An R2 Score of 1.0 means perfect predictions; 0 means the model is no
better than simply predicting the average salary every time.

## Overfitting

Overfitting happens when a model learns the training data "too well",
including its noise and randomness, and therefore performs poorly on
new, unseen data. Comparing training performance to testing performance
helps detect overfitting.

## Data Leakage

Data leakage happens when information from outside the training data
(especially from the test set) accidentally influences the model during
training, leading to unrealistically good results that won't hold up in
the real world. This project avoids leakage by splitting the data BEFORE
fitting the preprocessing pipeline, so the scaler and encoder are fitted
only on the training set.

## Why Was the Final Model Selected?

`backend/train_model.py` trains both Linear Regression and Random
Forest Regressor, evaluates both using the metrics above, and
automatically selects the model with the **higher R2 Score** (with
lower MAE/RMSE typically following the same pattern) as the final model
saved to `models/salary_prediction_model.pkl`. Because the synthetic
salary data in this project is generated from a mostly linear formula
with mild noise, Linear Regression tends to perform very well — but the
script will automatically pick whichever model actually performs
better on your generated data.
