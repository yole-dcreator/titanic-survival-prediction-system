from flask import Flask, render_template, request
import numpy as np
from tensorflow.keras.models import load_model
import joblib
import os

# Import necessary libraries
flask_app = Flask(__name__)

# Define paths for the model and scaler
KERAS_MODEL_PATH = "model.h5"
SCALER_PATH = "scaler.save"

# Load the trained machine learning model
prediction_model = load_model(KERAS_MODEL_PATH)

# Load the scaler object for data preprocessing
if os.path.exists(SCALER_PATH):
    feature_scaler = joblib.load(SCALER_PATH)
else:
    feature_scaler = None

@flask_app.route("/")
def main_page():
    """Serves the main HTML page."""
    return render_template("index.html")

@flask_app.route("/predict", methods=["POST"])
def get_prediction():
    """
    Processes form data, makes a prediction, and returns the result.
    """
    try:
        # Retrieve and convert form data to a list of floats
        passenger_features = [
            float(request.form["pclass"]),
            float(request.form["sex"]),
            float(request.form["age"]),
            float(request.form["sibsp"]),
            float(request.form["parch"])
        ]

        # Reshape data for the model
        reshaped_features = np.array(passenger_features).reshape(1, -1)

        # Apply scaling if the scaler is available
        if feature_scaler:
            scaled_features = feature_scaler.transform(reshaped_features)
        else:
            scaled_features = reshaped_features

        # Get the survival probability from the model
        survival_prediction = prediction_model.predict(scaled_features)
        survival_probability = float(survival_prediction[0][0])

        # Create the result message based on the prediction
        if survival_probability > 0.5:
            prediction_result = f"This person would have likely survived with a {survival_probability:.2%} confidence."
        else:
            prediction_result = f"This person would have likely not survived with a {(1 - survival_probability):.2%} confidence."
    except Exception as e:
        prediction_result = f"An error occurred: {str(e)}"

    return render_template("index.html", prediction=prediction_result)

# Start the Flask development server
if __name__ == "__main__":
    flask_app.run(debug=True)