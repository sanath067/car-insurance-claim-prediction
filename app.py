from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
import traceback

app = Flask(__name__)
CORS(app)

# Global variables for model components
model = None
scaler = None
label_encoders = None
categorical_cols = None
numerical_cols = None
feature_names = None

def train_and_save_model():
    """Train the model if artifacts don't exist"""
    global model, scaler, label_encoders, categorical_cols, numerical_cols, feature_names
    
    try:
        print("🔄 Training new model...")
        # Load the dataset
        df = pd.read_csv('Car_Insurance_claim.csv')
        print(f"Dataset loaded successfully! Shape: {df.shape}")
        
        # Remove ID column if exists
        if 'ID' in df.columns:
            df = df.drop('ID', axis=1)
        
        # Separate features and target
        X = df.drop('OUTCOME', axis=1)
        y = df['OUTCOME']
        
        # Identify categorical and numerical columns
        categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
        numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        print(f"Categorical columns: {categorical_cols}")
        print(f"Numerical columns: {numerical_cols}")
        
        # Handle missing values
        if numerical_cols:
            num_imputer = SimpleImputer(strategy='median')
            X[numerical_cols] = num_imputer.fit_transform(X[numerical_cols])
        
        if categorical_cols:
            cat_imputer = SimpleImputer(strategy='most_frequent')
            X[categorical_cols] = cat_imputer.fit_transform(X[categorical_cols])
        
        # Encode categorical features
        label_encoders = {}
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            label_encoders[col] = le
            print(f"Encoded {col}: {list(le.classes_)}")
        
        # Store feature names in correct order
        feature_names = list(X.columns)
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train models and select best one
        print("Training models...")
        
        # Logistic Regression
        lr_model = LogisticRegression(random_state=42, max_iter=1000)
        lr_model.fit(X_train, y_train)
        lr_score = lr_model.score(X_test, y_test)
        
        # Random Forest
        rf_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
        rf_model.fit(X_train, y_train)
        rf_score = rf_model.score(X_test, y_test)
        
        # Select best model
        if rf_score > lr_score:
            model = rf_model
            print(f"Selected Random Forest (Accuracy: {rf_score:.4f})")
        else:
            model = lr_model
            print(f"Selected Logistic Regression (Accuracy: {lr_score:.4f})")
        
        # Create artifacts directory and save model components
        os.makedirs('artifacts', exist_ok=True)
        joblib.dump(model, 'artifacts/model.joblib')
        joblib.dump(scaler, 'artifacts/scaler.joblib')
        joblib.dump(label_encoders, 'artifacts/label_encoders.joblib')
        joblib.dump(categorical_cols, 'artifacts/categorical_cols.joblib')
        joblib.dump(numerical_cols, 'artifacts/numerical_cols.joblib')
        joblib.dump(feature_names, 'artifacts/feature_names.joblib')
        
        print("✅ Model trained and saved successfully!")
        
    except Exception as e:
        print(f"❌ Error training model: {str(e)}")
        traceback.print_exc()

def load_model_artifacts():
    """Load model artifacts or train new model"""
    global model, scaler, label_encoders, categorical_cols, numerical_cols, feature_names
    
    try:
        # Check if artifacts exist
        required_files = ['model.joblib', 'scaler.joblib', 'label_encoders.joblib', 
                         'categorical_cols.joblib', 'numerical_cols.joblib', 'feature_names.joblib']
        
        if all(os.path.exists(f'artifacts/{file}') for file in required_files):
            # Load existing artifacts
            model = joblib.load('artifacts/model.joblib')
            scaler = joblib.load('artifacts/scaler.joblib')
            label_encoders = joblib.load('artifacts/label_encoders.joblib')
            categorical_cols = joblib.load('artifacts/categorical_cols.joblib')
            numerical_cols = joblib.load('artifacts/numerical_cols.joblib')
            feature_names = joblib.load('artifacts/feature_names.joblib')
            print("✅ Artifacts loaded successfully!")
        else:
            print("🔄 Artifacts not found. Training new model...")
            train_and_save_model()
            
    except Exception as e:
        print(f"❌ Error loading artifacts: {str(e)}")
        print("🔄 Training new model...")
        train_and_save_model()

def preprocess_input(input_data):
    """Preprocess input data to match model requirements"""
    try:
        # Create DataFrame
        df = pd.DataFrame([input_data])
        
        # Handle categorical features
        for col in categorical_cols:
            if col in df.columns:
                try:
                    # Transform using existing encoder
                    df[col] = label_encoders[col].transform([str(input_data[col])])
                except ValueError:
                    # Handle unseen categories by using the most frequent class (first class)
                    print(f"Warning: Unseen category '{input_data[col]}' for column '{col}'. Using default value.")
                    df[col] = 0
        
        # Ensure all required features are present
        for col in feature_names:
            if col not in df.columns:
                df[col] = 0  # Default value for missing features
        
        # Reorder columns to match training data
        df = df[feature_names]
        
        # Convert to correct data types
        for col in numerical_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        
        for col in categorical_cols:
            if col in df.columns:
                df[col] = df[col].astype(int)
        
        # Scale features
        scaled = scaler.transform(df)
        return scaled
        
    except Exception as e:
        print(f"Error in preprocessing: {str(e)}")
        traceback.print_exc()
        raise e

@app.route('/')
def home():
    """Serve the main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Make prediction endpoint"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No input data provided'}), 400
        
        print(f"Received data: {data}")
        
        # Preprocess input
        processed_data = preprocess_input(data)
        
        # Make prediction
        probability = model.predict_proba(processed_data)[0][1]
        prediction = model.predict(processed_data)[0]
        
        result = {
            'prediction': 'Claim' if prediction == 1 else 'No Claim',
            'prediction_value': int(prediction),
            'probability': float(probability),
            'probability_percent': float(probability * 100),
            'confidence': float(max(probability, 1 - probability)),
            'risk_level': 'High' if probability > 0.7 else 'Medium' if probability > 0.4 else 'Low'
        }
        
        print(f"Prediction result: {result}")
        return jsonify(result)
    
    except Exception as e:
        error_msg = str(e)
        print(f"Prediction error: {error_msg}")
        traceback.print_exc()
        return jsonify({
            'error': error_msg,
            'trace': traceback.format_exc()
        }), 500

@app.route('/model_info', methods=['GET'])
def model_info():
    """Get model information"""
    try:
        # Get sample values for each categorical column
        categorical_examples = {}
        for col in categorical_cols:
            if col in label_encoders:
                categorical_examples[col] = list(label_encoders[col].classes_)
        
        return jsonify({
            'model_type': type(model).__name__,
            'features': {
                'numerical': numerical_cols,
                'categorical': categorical_cols
            },
            'categorical_options': categorical_examples,
            'total_features': len(feature_names),
            'input_example': {
                'AGE': 45,
                'GENDER': 'Male',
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
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'scaler_loaded': scaler is not None,
        'encoders_loaded': label_encoders is not None,
        'features_loaded': feature_names is not None
    })

@app.route('/retrain', methods=['POST'])
def retrain_model():
    """Retrain the model endpoint"""
    try:
        train_and_save_model()
        return jsonify({'message': 'Model retrained successfully'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("🚗 Car Insurance Claim Prediction API")
    print("=" * 50)
    
    # Load or train model
    load_model_artifacts()
    
    # Create templates directory if it doesn't exist
    os.makedirs('templates', exist_ok=True)
    
    print("🚀 Starting Flask application...")
    app.run(host='0.0.0.0', port=5000, debug=True)