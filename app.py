import numpy as np
import pandas as pd
import pickle
from flask import Flask, request, jsonify
from flask_cors import CORS

# --- 1. Initialize the Flask App ---
app = Flask(__name__)
CORS(app)  # This enables Cross-Origin requests

# --- 2. Load Your Model ---
# This is the list of 14 features your model expects, in the exact order.
MODEL_FEATURES = [
    'Gender', 'Age', 'Working Professional or Student', 'Academic Pressure',
    'Work Pressure', 'Study Satisfaction', 'Job Satisfaction', 'Sleep Duration',
    'Dietary Habits', 'Degree', 'Have you ever had suicidal thoughts ?',
    'Work/Study Hours', 'Financial Stress', 'Family History of Mental Illness'
]

# Load the model from your .pkl file
try:
    with open('depression_model.pkl', 'rb') as f:
        model = pickle.load(f)
    print("--- Model loaded successfully! ---")
except FileNotFoundError:
    print("--- ERROR: 'depression_model.pkl' not found! ---")
    print("Please make sure the .pkl file is in the same folder as this 'app.py' script.")
    exit()

# --- 3. Define the Prediction "Route" ---
@app.route('/predict', methods=['POST'])
def predict():
    """
    Receives all 14 input features from the HTML form, formats them,
    and returns a real prediction from the loaded model.
    """
    try:
        # Get the JSON data sent from the HTML file
        data = request.json
        print(f"Received data: {data}")

        # Create a dictionary by extracting only the 14 features
        input_data = {}
        for feature in MODEL_FEATURES:
            input_data[feature] = float(data.get(feature, 0))

        # Convert the dictionary to a single-row DataFrame
        input_df = pd.DataFrame([input_data], columns=MODEL_FEATURES)
        
        print(f"Formatted DataFrame for model:\n{input_df}")

        # --- 4. Make the Prediction ---
        prediction = model.predict(input_df)
        probabilities = model.predict_proba(input_df)
        
        # Get the probability for the "1" class (Depression)
        risk_probability = probabilities[0][1]
        
        # --- 5. Send the Result Back ---
        return jsonify({
            'prediction': int(prediction[0]), # 0 or 1
            'probability': float(risk_probability)
        })

    except Exception as e:
        print(f"--- ERROR during prediction: {e} ---")
        return jsonify({'error': str(e)}), 500

# --- 6. Run the App ---
if __name__ == '__main__':
    # This starts the server on http://127.0.0.1:5000
    print("--- Starting Flask server at http://127.0.0.1:5000 ---")
    print("--- Your UI is now live! Open 'depression_analyzer.html' in your browser. ---")
    app.run(debug=True, port=5000)