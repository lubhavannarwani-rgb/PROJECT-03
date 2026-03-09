"""
California Housing Price Prediction Flask Application
Backend API for predicting house prices
"""

from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.config['JSON_SORT_KEYS'] = False

# Get the absolute path of this script's directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Load model and preprocessing objects
MODEL_PATH = os.path.join(SCRIPT_DIR, 'house_model.pkl')
SCALER_PATH = os.path.join(SCRIPT_DIR, 'house_scaler.pkl')
FEATURE_NAMES_PATH = os.path.join(SCRIPT_DIR, 'house_feature_names.pkl')

print("\n" + "="*60)
print("CALIFORNIA HOUSING PRICE PREDICTION SYSTEM")
print("="*60)
print(f"Script directory: {SCRIPT_DIR}")
print(f"Model path: {MODEL_PATH}")
print("="*60 + "\n")

# Check if model exists
if not os.path.exists(MODEL_PATH):
    print(f"Warning: Model file '{MODEL_PATH}' not found. Please run train_model.py first.")
    model = None
    scaler = None
    feature_names = None
else:
    try:
        print("Loading model...")
        model = joblib.load(MODEL_PATH)
        print("Loading scaler...")
        scaler = joblib.load(SCALER_PATH)
        print("Loading feature names...")
        feature_names = joblib.load(FEATURE_NAMES_PATH)
        print("✓ Model and preprocessing objects loaded successfully")
    except Exception as e:
        print(f"Error loading model: {e}")
        model = None
        scaler = None
        feature_names = None


@app.route('/')
def home():
    """Home page with prediction form"""
    return render_template('index.html')


@app.route('/api/system-info', methods=['GET'])
def system_info():
    """Verify this is the Housing Price Prediction system"""
    return jsonify({
        'success': True,
        'system': 'California Housing Price Prediction',
        'version': '1.0',
        'model_type': 'Linear Regression',
        'features': feature_names if feature_names is not None else [],
        'model_loaded': model is not None
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    """API endpoint for house price prediction"""
    try:
        if model is None or scaler is None:
            return jsonify({
                'success': False,
                'error': 'Model not loaded. Please train the model first using train_model.py'
            }), 500

        # Get JSON data from request
        data = request.get_json()
        
        if not data:
            return jsonify({
                'success': False,
                'error': 'No data provided'
            }), 400

        # Create feature array in correct order
        try:
            features = []
            for feature in feature_names:
                if feature not in data:
                    return jsonify({
                        'success': False,
                        'error': f'Missing feature: {feature}'
                    }), 400
                features.append(float(data[feature]))
            
            # Convert to numpy array and reshape
            X = np.array(features).reshape(1, -1)
            
            # Scale features
            X_scaled = scaler.transform(X)
            
            # Make prediction (price is in $100,000s)
            predicted_price = model.predict(X_scaled)[0]
            
            # Convert to actual dollars
            predicted_price_dollars = predicted_price * 100000
            
            return jsonify({
                'success': True,
                'predicted_price': round(predicted_price_dollars, 2),
                'predicted_price_display': f"${predicted_price_dollars:,.2f}",
                'predicted_units': round(predicted_price, 4),
                'message': f'Predicted House Price: ${predicted_price_dollars:,.2f}'
            })
        
        except ValueError as e:
            return jsonify({
                'success': False,
                'error': f'Invalid input values: {str(e)}'
            }), 400

    except Exception as e:
        print(f"Error during prediction: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/features', methods=['GET'])
def get_features():
    """API endpoint to get feature names and ranges"""
    if feature_names is None:
        return jsonify({
            'success': False,
            'error': 'Model not loaded'
        }), 500
    
    # California housing feature ranges
    ranges = {
        'MedInc': {'min': 0.5, 'max': 15.0, 'unit': '$10,000s', 'description': 'Median income in block group'},
        'HouseAge': {'min': 1, 'max': 52, 'unit': 'years', 'description': 'Median house age in block group'},
        'AveRooms': {'min': 1, 'max': 10, 'unit': 'rooms', 'description': 'Average number of rooms per household'},
        'AveBedrms': {'min': 0.5, 'max': 5, 'unit': 'bedrooms', 'description': 'Average number of bedrooms per household'},
        'Population': {'min': 100, 'max': 35000, 'unit': 'people', 'description': 'Block group population'},
        'AveOccup': {'min': 1, 'max': 10, 'unit': 'people', 'description': 'Average number of household members'},
        'Latitude': {'min': 32.0, 'max': 42.0, 'unit': 'degrees', 'description': 'Block group latitude'},
        'Longitude': {'min': -124.0, 'max': -114.0, 'unit': 'degrees', 'description': 'Block group longitude'}
    }
    
    return jsonify({
        'success': True,
        'features': feature_names,
        'ranges': ranges
    })


@app.route('/api/info', methods=['GET'])
def get_info():
    """Get information about the model"""
    return jsonify({
        'success': True,
        'model_info': {
            'type': 'Linear Regression',
            'description': 'Predicts California housing prices using linear regression',
            'target': 'Price in $100,000s'
        },
        'features': {
            'MedInc': 'Median income in block group ($10,000s)',
            'HouseAge': 'Median house age in block group (years)',
            'AveRooms': 'Average number of rooms per household',
            'AveBedrms': 'Average number of bedrooms per household',
            'Population': 'Block group population',
            'AveOccup': 'Average number of household members',
            'Latitude': 'Block group latitude',
            'Longitude': 'Block group longitude'
        }
    })


if __name__ == '__main__':
    print("\n" + "="*50)
    print("California Housing Price Prediction Flask App")
    print("="*50)
    app.run(debug=True, host='127.0.0.1', port=5002)

