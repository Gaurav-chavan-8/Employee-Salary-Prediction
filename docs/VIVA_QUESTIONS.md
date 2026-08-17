# Viva Questions & Answers

Short, easy-to-memorize answers for project presentations / viva exams.

**1. What is Machine Learning?**
A field of computer science where a model learns patterns from data
instead of being explicitly programmed with rules.

**2. Why is salary prediction a regression problem?**
Because the target (salary) is a continuous number, not a category.

**3. What is Linear Regression?**
An algorithm that models the relationship between features and the
target as a straight line (or hyperplane).

**4. Why use Random Forest?**
It combines many decision trees to capture more complex, non-linear
patterns and is usually more robust to outliers.

**5. What is R2 Score?**
A metric between 0 and 1 (can be negative for a very bad model) showing
how much of the variation in the target is explained by the model.
Closer to 1 is better.

**6. What is MAE?**
Mean Absolute Error — the average absolute difference between predicted
and actual values.

**7. What is MSE?**
Mean Squared Error — the average of the squared differences between
predicted and actual values; penalizes large errors more.

**8. What is RMSE?**
Root Mean Squared Error — the square root of MSE, expressed in the same
unit as the target variable.

**9. What is a feature?**
An input column used by the model to make a prediction (e.g. Age,
Experience, Job Role).

**10. What is the target variable?**
The column the model is trying to predict — here, it is Salary.

**11. Why split data into training and testing sets?**
To evaluate the model on data it has never seen, giving a fair estimate
of real-world performance.

**12. What is overfitting?**
When a model learns the training data too closely (including noise) and
performs poorly on new, unseen data.

**13. What is preprocessing?**
The process of cleaning and transforming raw data (scaling numbers,
encoding categories) so a Machine Learning model can use it.

**14. What is encoding?**
Converting text/categorical values into numbers, since ML models cannot
process text directly. This project uses One-Hot Encoding.

**15. What is Streamlit?**
A Python library used to quickly build interactive web applications
without needing HTML, CSS or JavaScript.

**16. What is joblib?**
A Python library used to save (serialize) and load trained ML models
and objects efficiently.

**17. What is a .pkl file?**
A "pickle" file — a binary file format used to save Python objects
(like a trained model) to disk so they can be reloaded later without
retraining.

**18. What is a Pipeline in scikit-learn?**
An object that chains preprocessing steps and a model together, so they
are always applied in the same order and can be saved/loaded as one
unit.

**19. What is data leakage?**
When information from outside the training set (especially the test
set) accidentally influences training, leading to unrealistically good
but misleading results.

**20. What is StandardScaler used for?**
To scale numeric features so they have a mean of 0 and standard
deviation of 1, which helps some models (like Linear Regression)
perform better.

**21. What is OneHotEncoder used for?**
To convert a categorical column into multiple binary (0/1) columns, one
for each category.

**22. Why compare multiple models instead of using just one?**
Different algorithms perform differently depending on the data. Testing
more than one and comparing metrics helps choose the model that
performs best on this specific dataset.

**23. What does random_state=42 do?**
It fixes the randomness used in data splitting/model training so that
results are reproducible every time the code is run.

**24. Why is Previous_Salary used as an input feature?**
Because an employee's past salary is a strong real-world indicator of
their current market value and pay trajectory.

**25. How is the predicted salary displayed to the user?**
In two formats: LPA (Lakhs Per Annum, e.g. ₹7.25 LPA) and full Indian
Rupee format (e.g. ₹7,25,000 per year).
