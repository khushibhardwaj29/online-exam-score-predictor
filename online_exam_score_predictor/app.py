from flask import Flask, render_template, request
import numpy as np
import joblib
import csv
import os

app = Flask(__name__)

# Load trained model
model = joblib.load("model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        study_hours = float(request.form["study_hours"])
        attendance = float(request.form["attendance"])
        assignment = float(request.form["assignment"])
        mock_test = float(request.form["mock_test"])
        previous_marks = float(request.form["previous_marks"])
        participation = float(request.form["participation"])

        # Prepare input for prediction
        features = np.array([[study_hours, attendance, assignment, mock_test, previous_marks, participation]])

        # Predict score
        predicted_score = model.predict(features)[0]

        # Record the prediction for future use
        file_exists = os.path.isfile("predictions.csv")
        with open("predictions.csv", "a", newline="") as csvfile:
            fieldnames = ["StudyHours", "Attendance", "Assignment", "MockTest", "PreviousMarks", "Participation", "PredictedScore"]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow({
                "StudyHours": study_hours,
                "Attendance": attendance,
                "Assignment": assignment,
                "MockTest": mock_test,
                "PreviousMarks": previous_marks,
                "Participation": participation,
                "PredictedScore": predicted_score
            })

        return render_template(
            "index.html",
            prediction_text=f"Predicted Final Exam Score: {predicted_score:.2f}"
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text=f"Error: {str(e)}"
        )

if __name__ == "__main__":
    app.run(debug=True)