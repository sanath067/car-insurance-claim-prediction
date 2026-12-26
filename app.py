import os

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(BASE_DIR, 'artifacts')

app = Flask(__name__)
CORS(app)


def load_artifact(name):
    path = os.path.join(ARTIFACTS_DIR, f'{name}.joblib')
    if not os.path.exists(path):
        raise RuntimeError(f"Missing {path}. Run 'python model.py' to train the model first.")
    return joblib.load(path)


# Loaded at import time so it also works under a production server (gunicorn)
model = load_artifact('model')
scaler = load_artifact('scaler')
label_encoders = load_artifact('label_encoders')
categorical_cols = load_artifact('categorical_cols')
numerical_cols = load_artifact('numerical_cols')
feature_names = load_artifact('feature_names')

# The range of credit scores accepted by the form
MIN_CREDIT_SCORE = 300
MAX_CREDIT_SCORE = 850

EXAMPLE_INPUT = {
    'AGE': 45,
    'GENDER': 'male',
    'RACE': 'majority',
    'DRIVING_EXPERIENCE': '10-19y',
    'EDUCATION': 'high school',
    'INCOME': 'upper class',
    'CREDIT_SCORE': 750,
    'VEHICLE_OWNERSHIP': 1,
    'VEHICLE_YEAR': 'before 2015',
    'MARRIED': 1,
    'CHILDREN': 2,
    'POSTAL_CODE': 10238,
    'ANNUAL_MILEAGE': 12000,
    'VEHICLE_TYPE': 'sedan',
    'SPEEDING_VIOLATIONS': 0,
    'DUIS': 0,
    'PAST_ACCIDENTS': 1
}


class InvalidInput(ValueError):
    """The submitted data is missing a field or has an unusable value"""


def to_number(field, value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise InvalidInput(f'{field} must be a number')
    if not 0 <= number < float('inf'):
        raise InvalidInput(f'{field} must be zero or more')
    return number


def age_group(age):
    """Convert an age in years to the age groups used in the dataset"""
    if age < 16 or age > 120:
        raise InvalidInput('AGE must be between 16 and 120')
    if age < 26:
        return '16-25'
    if age < 40:
        return '26-39'
    if age < 65:
        return '40-64'
    return '65+'


def preprocess_input(input_data):
    """Convert form values to the format the model was trained on"""
    missing = [col for col in feature_names if input_data.get(col) in (None, '')]
    if missing:
        raise InvalidInput('Missing fields: ' + ', '.join(missing))

    row = {col: input_data[col] for col in feature_names}
    row['AGE'] = age_group(to_number('AGE', row['AGE']))
    row['GENDER'] = str(row['GENDER']).lower()

    for col in numerical_cols:
        row[col] = to_number(col, row[col])

    # The dataset stores credit scores on a 0-1 scale
    if not MIN_CREDIT_SCORE <= row['CREDIT_SCORE'] <= MAX_CREDIT_SCORE:
        raise InvalidInput(f'CREDIT_SCORE must be between {MIN_CREDIT_SCORE} and {MAX_CREDIT_SCORE}')
    row['CREDIT_SCORE'] = (row['CREDIT_SCORE'] - MIN_CREDIT_SCORE) / (MAX_CREDIT_SCORE - MIN_CREDIT_SCORE)

    for col in categorical_cols:
        options = list(label_encoders[col].classes_)
        if row[col] not in options:
            raise InvalidInput(f"{col} must be one of: {', '.join(options)}")
        row[col] = options.index(row[col])

    df = pd.DataFrame([row], columns=feature_names)
    return pd.DataFrame(scaler.transform(df), columns=feature_names)


@app.route('/')
def home():
    """Serve the main page"""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Make prediction endpoint"""
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not data:
        return jsonify({'error': 'No input data provided'}), 400

    try:
        processed_data = preprocess_input(data)
        probability = float(model.predict_proba(processed_data)[0][1])
        prediction = int(model.predict(processed_data)[0])
    except InvalidInput as e:
        return jsonify({'error': str(e)}), 400
    except Exception:
        app.logger.exception('Prediction failed')
        return jsonify({'error': 'Prediction failed. Please try again.'}), 500

    return jsonify({
        'prediction': 'Claim' if prediction == 1 else 'No Claim',
        'prediction_value': prediction,
        'probability': probability,
        'probability_percent': probability * 100,
        'confidence': max(probability, 1 - probability),
        'risk_level': 'High' if probability > 0.7 else 'Medium' if probability > 0.4 else 'Low'
    })


@app.route('/model_info', methods=['GET'])
def model_info():
    """Get model information"""
    return jsonify({
        'model_type': type(model).__name__,
        'features': {
            'numerical': numerical_cols,
            'categorical': categorical_cols
        },
        'categorical_options': {col: list(label_encoders[col].classes_) for col in categorical_cols},
        'total_features': len(feature_names),
        'input_example': EXAMPLE_INPUT
    })


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'model_loaded': True})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)))
