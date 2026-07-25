import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

print("🚗 Car Insurance Claim Prediction Model")
print("="*50)

# Step 1: Load the dataset
print("\n📊 Step 1: Loading Dataset...")
try:
    df = pd.read_csv('Car_Insurance_claim.csv')
    print(f"✅ Dataset loaded successfully!")
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
except FileNotFoundError:
    print("❌ Error: 'Car_Insurance_claim.csv' file not found!")
    print("Please ensure the file is in the same directory as this script.")
    exit()

# Step 2: Data Exploration
print("\n🔍 Step 2: Data Exploration...")
print("\nDataset Info:")
print(df.info())
print("\nFirst 5 rows:")
print(df.head())
print("\nDataset Description:")
print(df.describe())
print("\nMissing Values:")
print(df.isnull().sum())

# Check target variable distribution
if 'OUTCOME' in df.columns:
    print(f"\nTarget Variable Distribution:")
    print(df['OUTCOME'].value_counts())
    print(f"Claim Rate: {df['OUTCOME'].mean():.2%}")
else:
    print("❌ Error: 'OUTCOME' column not found in dataset!")
    print("Available columns:", df.columns.tolist())
    exit()

# Step 3: Data Preprocessing
print("\n🛠️ Step 3: Data Preprocessing...")

# Remove ID column if exists
if 'ID' in df.columns:
    df = df.drop('ID', axis=1)
    print("✅ Removed ID column")

# Separate features and target
X = df.drop('OUTCOME', axis=1)
y = df['OUTCOME']

# Identify categorical and numerical columns
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

print(f"Categorical columns: {categorical_cols}")
print(f"Numerical columns: {numerical_cols}")

# Step 4: Handle Missing Values
print("\n🔧 Step 4: Handling Missing Values...")

# Handle missing values in numerical columns
if numerical_cols:
    num_imputer = SimpleImputer(strategy='median')
    X[numerical_cols] = num_imputer.fit_transform(X[numerical_cols])

# Handle missing values in categorical columns
if categorical_cols:
    cat_imputer = SimpleImputer(strategy='most_frequent')
    X[categorical_cols] = cat_imputer.fit_transform(X[categorical_cols])

print("✅ Missing values handled successfully!")

# Step 5: Encode Categorical Features
print("\n🏷️ Step 5: Encoding Categorical Features...")

# Use Label Encoding for categorical variables
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    label_encoders[col] = le
    print(f"Encoded {col}: {list(le.classes_)}")

print(f"✅ Encoded {len(categorical_cols)} categorical features!")

# Step 6: Feature Scaling
print("\n📏 Step 6: Feature Scaling...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

print("✅ Features scaled successfully!")

# Step 7: Split into Train/Test Sets
print("\n🎯 Step 7: Splitting Data...")
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set shape: {X_train.shape}")
print(f"Test set shape: {X_test.shape}")
print(f"Training set claim rate: {y_train.mean():.2%}")
print(f"Test set claim rate: {y_test.mean():.2%}")

# Step 8: Train Models
print("\n🤖 Step 8: Training Models...")

# Logistic Regression
print("Training Logistic Regression...")
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train, y_train)

# Random Forest
print("Training Random Forest...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
rf_model.fit(X_train, y_train)

print("✅ Models trained successfully!")

# Step 9: Model Evaluation
print("\n📈 Step 9: Model Evaluation...")

# Logistic Regression Evaluation
lr_pred = lr_model.predict(X_test)
lr_pred_proba = lr_model.predict_proba(X_test)[:, 1]
lr_accuracy = accuracy_score(y_test, lr_pred)
lr_auc = roc_auc_score(y_test, lr_pred_proba)

print(f"\n🔹 Logistic Regression Results:")
print(f"Accuracy: {lr_accuracy:.4f} ({lr_accuracy:.2%})")
print(f"ROC-AUC: {lr_auc:.4f}")

# Random Forest Evaluation
rf_pred = rf_model.predict(X_test)
rf_pred_proba = rf_model.predict_proba(X_test)[:, 1]
rf_accuracy = accuracy_score(y_test, rf_pred)
rf_auc = roc_auc_score(y_test, rf_pred_proba)

print(f"\n🌲 Random Forest Results:")
print(f"Accuracy: {rf_accuracy:.4f} ({rf_accuracy:.2%})")
print(f"ROC-AUC: {rf_auc:.4f}")

# Choose the best model
if rf_auc > lr_auc:
    best_model = rf_model
    best_pred_proba = rf_pred_proba
    model_name = "Random Forest"
    print(f"\n🏆 Best Model: Random Forest (AUC: {rf_auc:.4f})")
else:
    best_model = lr_model
    best_pred_proba = lr_pred_proba
    model_name = "Logistic Regression"
    print(f"\n🏆 Best Model: Logistic Regression (AUC: {lr_auc:.4f})")

# Step 10: Save Model Components
print("\n💾 Step 10: Saving Model Components...")

# Create artifacts directory
os.makedirs('artifacts', exist_ok=True)

# Save model components
joblib.dump(best_model, 'artifacts/model.joblib')
joblib.dump(scaler, 'artifacts/scaler.joblib')
joblib.dump(label_encoders, 'artifacts/label_encoders.joblib')
joblib.dump(categorical_cols, 'artifacts/categorical_cols.joblib')
joblib.dump(numerical_cols, 'artifacts/numerical_cols.joblib')

# Save feature names in the correct order
feature_names = list(X.columns)
joblib.dump(feature_names, 'artifacts/feature_names.joblib')

print("✅ Model components saved successfully!")
print(f"   • Model: {model_name}")
print(f"   • Scaler: StandardScaler")
print(f"   • Label Encoders: {len(label_encoders)} encoders")
print(f"   • Feature Names: {len(feature_names)} features")

# Step 11: Create Prediction Function
def predict_claim_probability(input_data):
    """
    Predict insurance claim probability for new data
    """
    try:
        # Load model components
        model = joblib.load('artifacts/model.joblib')
        scaler = joblib.load('artifacts/scaler.joblib')
        label_encoders = joblib.load('artifacts/label_encoders.joblib')
        feature_names = joblib.load('artifacts/feature_names.joblib')
        
        # Create DataFrame
        df = pd.DataFrame([input_data])
        
        # Handle categorical encoding
        for col in label_encoders.keys():
            if col in df.columns:
                try:
                    df[col] = label_encoders[col].transform([str(input_data[col])])
                except ValueError:
                    # Handle unseen categories
                    df[col] = 0  # or use most frequent class
        
        # Ensure all required columns are present
        for col in feature_names:
            if col not in df.columns:
                df[col] = 0
        
        # Reorder columns to match training data
        df = df[feature_names]
        
        # Scale features
        X_scaled = scaler.transform(df)
        
        # Make prediction
        probability = model.predict_proba(X_scaled)[0][1]
        prediction = model.predict(X_scaled)[0]
        
        return {
            'prediction': int(prediction),
            'probability': float(probability),
            'confidence': float(max(probability, 1-probability)),
            'risk_level': 'High' if probability > 0.7 else 'Medium' if probability > 0.4 else 'Low'
        }
        
    except Exception as e:
        return {'error': str(e)}

# Test the prediction function
print("\n🧪 Step 11: Testing Prediction Function...")
sample_data = {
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

test_result = predict_claim_probability(sample_data)
print(f"Test prediction result: {test_result}")

print("\n🎉 Model Training Complete!")
print("="*50)
print(f"✅ Model Performance Summary:")
print(f"   • Best Model: {model_name}")
print(f"   • Accuracy: {max(lr_accuracy, rf_accuracy):.2%}")
print(f"   • ROC-AUC: {max(lr_auc, rf_auc):.4f}")
print(f"   • Model artifacts saved in 'artifacts/' directory")
print(f"   • Ready for deployment with Flask API!")