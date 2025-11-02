# app.py
from flask import Flask, render_template, request
import joblib
import numpy as np

# ----------------------------------------
# Initialize Flask app
# ----------------------------------------
app = Flask(__name__)

# Load the trained model
model = joblib.load('insurance_model.pkl')

# ----------------------------------------
# Home Page
# ----------------------------------------
@app.route('/')
def home():
    return render_template('index.html')

# ----------------------------------------
# Prediction Route
# ----------------------------------------
@app.route('/predict', methods=['POST'])
def predict():
    age = float(request.form['age'])
    income = float(request.form['income'])

    input_data = np.array([[age, income]])
    prediction = model.predict(input_data)[0]

    if prediction == 1:
        result = "✅ This person is likely to buy insurance."
    else:
        result = "❌ This person is unlikely to buy insurance."

    return render_template('index.html', prediction_text=result)

# ----------------------------------------
# Run the app
# ----------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
