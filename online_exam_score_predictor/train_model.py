import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# Load dataset
data = pd.read_csv("student_exam_data.csv")

# Input features
X = data[["StudyHours", "Attendance", "Assignment", "MockTest", "PreviousMarks", "Participation"]]

# Output
y = data["FinalScore"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
joblib.dump(model, "model.pkl")

print("Model trained and saved as model.pkl")