# Import libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Sample dataset
data = {
    "Hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Marks": [35, 40, 50, 55, 60, 65, 70, 75, 85, 95]
}

# Convert to dataframe
df = pd.DataFrame(data)

# Features and target
X = df[["Hours"]]   # Independent variable
y = df["Marks"]     # Dependent variable

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predict marks
y_pred = model.predict(X_test)

# Evaluate model
print("Predicted Marks:", y_pred)
print("Actual Marks:", y_test.values)

print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Predict marks for new student
hours = np.array([[7]])
predicted_marks = model.predict(hours)

print("Predicted Marks for 7 hours study:", predicted_marks[0])