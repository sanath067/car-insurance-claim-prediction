import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Set random seed for reproducibility
np.random.seed(42)

print("🔄 Creating sample Car Insurance Claim dataset...")

# Number of samples
n_samples = 10000

# Create synthetic data that matches the real dataset structure
data = {
    'ID': range(1, n_samples + 1),
    'AGE': np.random.randint(16, 80, n_samples),
    'GENDER': np.random.choice(['Male', 'Female'], n_samples),
    'RACE': np.random.choice(['majority', 'minority'], n_samples, p=[0.7, 0.3]),
    'DRIVING_EXPERIENCE': np.random.choice(['0-9y', '10-19y', '20-29y', '30y+'], n_samples, p=[0.2, 0.3, 0.3, 0.2]),
    'EDUCATION': np.random.choice(['none', 'high school', 'university'], n_samples, p=[0.1, 0.5, 0.4]),
    'INCOME': np.random.choice(['poverty', 'working class', 'middle class', 'upper class'], n_samples, p=[0.15, 0.35, 0.35, 0.15]),
    'CREDIT_SCORE': np.random.randint(300, 851, n_samples),
    'VEHICLE_OWNERSHIP': np.random.choice([0, 1], n_samples, p=[0.2, 0.8]),
    'VEHICLE_YEAR': np.random.choice(['before 2015', 'after 2015'], n_samples, p=[0.6, 0.4]),
    'MARRIED': np.random.choice([0, 1], n_samples, p=[0.4, 0.6]),
    'CHILDREN': np.random.poisson(1.5, n_samples),  # Average 1.5 children
    'POSTAL_CODE': np.random.randint(10000, 99999, n_samples),
    'ANNUAL_MILEAGE': np.random.normal(12000, 5000, n_samples).astype(int),
    'VEHICLE_TYPE': np.random.choice(['sedan', 'sports car'], n_samples, p=[0.85, 0.15]),
    'SPEEDING_VIOLATIONS': np.random.poisson(1.2, n_samples),  # Average 1.2 violations
    'DUIS': np.random.poisson(0.1, n_samples),  # Low probability
    'PAST_ACCIDENTS': np.random.poisson(0.8, n_samples)  # Average 0.8 accidents
}

# Create DataFrame
df = pd.DataFrame(data)

# Ensure reasonable bounds
df['CHILDREN'] = df['CHILDREN'].clip(0, 8)
df['ANNUAL_MILEAGE'] = df['ANNUAL_MILEAGE'].clip(1000, 50000)
df['SPEEDING_VIOLATIONS'] = df['SPEEDING_VIOLATIONS'].clip(0, 15)
df['DUIS'] = df['DUIS'].clip(0, 5)
df['PAST_ACCIDENTS'] = df['PAST_ACCIDENTS'].clip(0, 10)

# Create realistic outcome based on risk factors
# Higher probability of claims for:
# - Younger drivers
# - Sports cars
# - More violations/accidents
# - Higher annual mileage
# - DUIs

risk_score = (
    (df['AGE'] < 25) * 0.3 +  # Young drivers
    (df['VEHICLE_TYPE'] == 'sports car') * 0.4 +  # Sports cars
    (df['SPEEDING_VIOLATIONS'] > 2) * 0.3 +  # Multiple violations
    (df['PAST_ACCIDENTS'] > 1) * 0.5 +  # Multiple accidents
    (df['DUIS'] > 0) * 0.6 +  # Any DUI
    (df['ANNUAL_MILEAGE'] > 20000) * 0.2 +  # High mileage
    (df['CREDIT_SCORE'] < 600) * 0.1 +  # Poor credit
    np.random.normal(0, 0.2, n_samples)  # Random noise
)

# Convert to probability and then binary outcome
probability = 1 / (1 + np.exp(-risk_score))  # Sigmoid function
df['OUTCOME'] = (probability > np.random.random(n_samples)).astype(int)

# Show statistics
print(f"Dataset created with {len(df)} samples")
print(f"Claim rate: {df['OUTCOME'].mean():.2%}")
print(f"Features: {list(df.columns)}")

# Display first few rows
print("\nFirst 5 rows:")
print(df.head())

# Save to CSV
df.to_csv('Car_Insurance_claim.csv', index=False)
print(f"\n✅ Dataset saved as 'Car_Insurance_claim.csv'")

# Show some basic statistics
print("\n📊 Dataset Statistics:")
print(df.describe())

print(f"\n🎯 Target Variable Distribution:")
print(df['OUTCOME'].value_counts())

print("\n✅ Sample dataset creation complete!")