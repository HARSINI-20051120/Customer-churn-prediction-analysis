from flask import Flask, render_template, request
import pandas as pd
import pickle
from collections import defaultdict

# --- Model Loading with Error Handling ---
try:
    # NOTE: Ensure 'best_model.pkl', 'encoder.pkl', and 'scaler.pkl' are in the same directory.
    with open('best_model.pkl', 'rb') as model_file:
        loaded_model = pickle.load(model_file)
    with open('encoder.pkl', 'rb') as encoders_file:
        encoders = pickle.load(encoders_file)
    with open('scaler.pkl', 'rb') as scaler_file:
        scaler_data = pickle.load(scaler_file)
    MODEL_LOADED = True
except FileNotFoundError:
    print("Error: Model or preprocessing files not found. Prediction will be disabled.")
    loaded_model, encoders, scaler_data = None, None, None
    MODEL_LOADED = False

app = Flask(__name__)

# Dictionary to store customer access counts
customer_access = defaultdict(lambda: {'name': None, 'count': 0})

def make_prediction(input_data):
    if not MODEL_LOADED:
        return "N/A (Model Not Loaded)", 0.0

    input_df = pd.DataFrame([input_data])

    # Encode categorical data
    for col, encoder in encoders.items():
        try:
            # Categorical features must be transformed correctly (e.g., 'SeniorCitizen' as string '0' or '1')
            input_df[col] = encoder.transform(input_df[col])
        except ValueError:
            # Catches the "unrecognized category" error from the encoder
            print(f"Prediction Error: Category in column {col} not recognized by encoder.")
            return "Error", 0.0 # Return an error flag

    # Scale numerical data
    numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    input_df[numerical_cols] = scaler_data.transform(input_df[numerical_cols])

    prediction = loaded_model.predict(input_df)[0]
    probability = loaded_model.predict_proba(input_df)[0, 1]
    return "Churn" if prediction == 1 else "No Churn", round(probability * 100, 2)

@app.route('/', methods=['GET', 'POST'])
def index():
    message = None
    prediction = None
    probability = None

    if request.method == 'POST':
        # Use .get() for safe access to prevent BadRequestKeyError
        customer_id = request.form.get('customer_id')
        customer_name = request.form.get('customer_name')
        
        # --- Data Collection and Validation ---
        try:
            # 1. Validate and cast numeric data with safety checks
            tenure_val = int(request.form.get('tenure') or 0) # Default to 0 if empty
            monthly_charges_val = float(request.form.get('MonthlyCharges') or 0.0) # Default to 0.0 if empty
            
            # Handle TotalCharges: can be empty string for new customers
            total_charges_raw = request.form.get('TotalCharges')
            total_charges_val = float(total_charges_raw) if total_charges_raw else 0.0

            input_data = {
                'gender': request.form.get('gender'),
                # FIX 1: SeniorCitizen must be a string '0' or '1' for the encoder.
                'SeniorCitizen': request.form.get('SeniorCitizen'), 
                'Partner': request.form.get('Partner'),
                'Dependents': request.form.get('Dependents'),
                'tenure': tenure_val,
                'PhoneService': request.form.get('PhoneService'),
                'MultipleLines': request.form.get('MultipleLines'),
                'InternetService': request.form.get('InternetService'),
                'OnlineSecurity': request.form.get('OnlineSecurity'),
                'OnlineBackup': request.form.get('OnlineBackup'),
                'DeviceProtection': request.form.get('DeviceProtection'),
                'TechSupport': request.form.get('TechSupport'),
                'StreamingTV': request.form.get('StreamingTV'),
                'StreamingMovies': request.form.get('StreamingMovies'),
                'Contract': request.form.get('Contract'),
                'PaperlessBilling': request.form.get('PaperlessBilling'),
                'PaymentMethod': request.form.get('PaymentMethod'),
                'MonthlyCharges': monthly_charges_val,
                'TotalCharges': total_charges_val,
            }

        except (ValueError, TypeError) as e:
            # Catches errors if user enters non-numeric data
            message = "Error: Please ensure Tenure, Monthly Charges, and Total Charges are valid numbers."
            return render_template('index.html', message=message, prediction=None, probability=None)

        # --- Prediction ---
        prediction, probability = make_prediction(input_data)

        if prediction == "Error":
            message = "Prediction failed: An input value (e.g., in Internet Service options) was not recognized by the model. Please re-check all selections."
            prediction = None
            probability = None
        else:
            # --- Access Tracking Logic (Executed only if prediction was successful) ---
            if customer_id and customer_name:
                # Set name if it's the first time, otherwise use the stored name
                if customer_access[customer_id]['name'] is None:
                    customer_access[customer_id]['name'] = customer_name
                
                customer_access[customer_id]['count'] += 1
                
                display_name = customer_access[customer_id]['name']
                message = f"Prediction for {display_name} (ID: {customer_id}). Accessed {customer_access[customer_id]['count']} time(s)."
            else:
                 message = "Prediction successful! (Customer ID/Name missing for tracking)."


    return render_template(
        'index.html',
        message=message,
        prediction=prediction,
        probability=probability
    )

if __name__ == '__main__':
    app.run(debug=True)