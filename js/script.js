/**
 * California Housing Price Prediction - Frontend JavaScript
 * Handles form submission and displays prediction results
 */

// DOM Elements
const predictionForm = document.getElementById('predictionForm');
const loadingSpinner = document.getElementById('loadingSpinner');
const errorMessage = document.getElementById('errorMessage');
const resultCard = document.getElementById('resultCard');
const infoCard = document.getElementById('infoCard');
const predictionResult = document.getElementById('predictionResult');
const priceDisplay = document.getElementById('priceDisplay');
const resultMessage = document.getElementById('resultMessage');

// API Base URL
const API_BASE = '';

// Feature information
const featureInfo = {
    'MedInc': 'Median income in block group ($10,000s)',
    'HouseAge': 'Median house age in block group (years)',
    'AveRooms': 'Average number of rooms per household',
    'AveBedrms': 'Average number of bedrooms per household',
    'Population': 'Block group population',
    'AveOccup': 'Average number of household members',
    'Latitude': 'Block group latitude',
    'Longitude': 'Block group longitude'
};

/**
 * Initialize the application
 */
document.addEventListener('DOMContentLoaded', function() {
    console.log('California Housing Price Predictor initialized');
    
    // Check if model is loaded
    checkModelStatus();
    
    // Set up form submission handler
    if (predictionForm) {
        predictionForm.addEventListener('submit', handleFormSubmit);
    }
});

/**
 * Check if the model is loaded on the server
 */
async function checkModelStatus() {
    try {
        const response = await fetch(`${API_BASE}/api/system-info`);
        const data = await response.json();
        
        if (data.model_loaded) {
            console.log('Model loaded successfully');
            console.log('Model type:', data.model_type);
            console.log('Features:', data.features);
        } else {
            console.warn('Model not loaded');
            showError('Model not loaded. Please run train_model.py first.');
        }
    } catch (error) {
        console.error('Error checking model status:', error);
    }
}

/**
 * Handle form submission
 */
async function handleFormSubmit(event) {
    event.preventDefault();
    
    // Hide previous results
    hideResults();
    
    // Show loading spinner
    showLoading();
    
    // Get form data
    const formData = {
        MedInc: parseFloat(document.getElementById('MedInc').value),
        HouseAge: parseFloat(document.getElementById('HouseAge').value),
        AveRooms: parseFloat(document.getElementById('AveRooms').value),
        AveBedrms: parseFloat(document.getElementById('AveBedrms').value),
        Population: parseFloat(document.getElementById('Population').value),
        AveOccup: parseFloat(document.getElementById('AveOccup').value),
        Latitude: parseFloat(document.getElementById('Latitude').value),
        Longitude: parseFloat(document.getElementById('Longitude').value)
    };
    
    try {
        // Send prediction request
        const response = await fetch(`${API_BASE}/api/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(formData)
        });
        
        const data = await response.json();
        
        // Hide loading spinner
        hideLoading();
        
        if (data.success) {
            // Display prediction results
            displayResults(data);
        } else {
            // Show error message
            showError(data.error || 'Prediction failed');
        }
        
    } catch (error) {
        // Hide loading spinner
        hideLoading();
        
        // Show error message
        showError('Network error: ' + error.message);
    }
}

/**
 * Display prediction results
 */
function displayResults(data) {
    // Set prediction price
    predictionResult.textContent = data.predicted_units.toFixed(4);
    
    // Set price display in dollars
    priceDisplay.textContent = data.predicted_price_display;
    
    // Set result message
    resultMessage.textContent = data.message;
    
    // Show result card and info card
    resultCard.classList.remove('hidden');
    infoCard.classList.remove('hidden');
}

/**
 * Show error message
 */
function showError(message) {
    errorMessage.textContent = message;
    errorMessage.classList.remove('hidden');
}

/**
 * Show loading spinner
 */
function showLoading() {
    loadingSpinner.classList.remove('hidden');
    predictionForm.classList.add('hidden');
}

/**
 * Hide loading spinner
 */
function hideLoading() {
    loadingSpinner.classList.add('hidden');
    predictionForm.classList.remove('hidden');
}

/**
 * Hide all result elements
 */
function hideResults() {
    errorMessage.classList.add('hidden');
    resultCard.classList.add('hidden');
    infoCard.classList.add('hidden');
}

/**
 * Reset form for new prediction
 */
function resetForm() {
    // Reset form values
    predictionForm.reset();
    
    // Hide results
    hideResults();
    
    // Scroll to top
    window.scrollTo({ top: 0, behavior: 'smooth' });
}

