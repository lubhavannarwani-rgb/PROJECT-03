"""
California Housing Price Prediction Model Training
Trains and saves the Linear Regression model
"""

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Get the absolute path of this script's directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

print("\n" + "="*60)
print("CALIFORNIA HOUSING PRICE PREDICTION - MODEL TRAINING")
print("="*60)

# Load California Housing dataset
print("\nLoading California Housing dataset...")
data = fetch_california_housing()

# Create DataFrame
df = pd.DataFrame(data.data, columns=data.feature_names)
df['Price'] = data.target

print(f"Dataset shape: {df.shape}")
print(f"Features: {data.feature_names}")
print(f"Target: Price (in $100,000s)")

# Check for null values
print(f"\nNull values:\n{df.isnull().sum()}")

# Display correlation
print(f"\nCorrelation with Price:")
print(df.corr()['Price'].sort_values(ascending=False))

# Filter data: only MedInc > mean
print("\nFiltering data...")
print(f"Original samples: {len(df)}")

mean_medinc = df['MedInc'].mean()
print(f"Mean MedInc: {mean_medinc:.4f}")

df_filtered = df[df['MedInc'] > mean_medinc]
print(f"After MedInc filter: {len(df_filtered)}")

# Define features and target
X = df_filtered.drop('Price', axis=1)
y = df_filtered['Price']

feature_names = X.columns.tolist()
print(f"\nFeatures: {feature_names}")
print(f"Target variable: Price")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# Scale features
print("\nScaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Linear Regression model
print("Training Linear Regression model...")
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# Make predictions
y_pred_train = model.predict(X_train_scaled)
y_pred_test = model.predict(X_test_scaled)

# Evaluate model
train_mae = mean_absolute_error(y_train, y_pred_train)
test_mae = mean_absolute_error(y_test, y_pred_test)

train_mse = mean_squared_error(y_train, y_pred_train)
test_mse = mean_squared_error(y_test, y_pred_test)

train_r2 = r2_score(y_train, y_pred_train)
test_r2 = r2_score(y_test, y_pred_test)

print(f"\nModel Performance:")
print(f"Training Set:")
print(f"  MAE: ${train_mae * 100000:.2f}")
print(f"  MSE: ${train_mse * 100000:.2f}")
print(f"  R² Score: {train_r2:.4f}")

print(f"\nTest Set:")
print(f"  MAE: ${test_mae * 100000:.2f}")
print(f"  MSE: ${test_mse * 100000:.2f}")
print(f"  R² Score: {test_r2:.4f}")

# Display model coefficients
print(f"\nModel Coefficients:")
for feature, coef in zip(feature_names, model.coef_):
    print(f"  {feature}: {coef:.4f}")
print(f"  Intercept: {model.intercept_:.4f}")

# Save model and preprocessing objects
print("\nSaving model and preprocessing objects...")
model_save_path = os.path.join(SCRIPT_DIR, 'house_model.pkl')
scaler_save_path = os.path.join(SCRIPT_DIR, 'house_scaler.pkl')
feature_names_save_path = os.path.join(SCRIPT_DIR, 'house_feature_names.pkl')

joblib.dump(model, model_save_path)
joblib.dump(scaler, scaler_save_path)
joblib.dump(feature_names, feature_names_save_path)

print(f"✓ Model saved at: {model_save_path}")
print(f"✓ Scaler saved at: {scaler_save_path}")
print(f"✓ Feature names saved at: {feature_names_save_path}")

print("\n" + "="*60)
print("Model training complete!")
print("="*60 + "\n")

