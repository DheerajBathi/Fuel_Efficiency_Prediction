from flask import Flask, request, jsonify, render_template
import numpy as np
import joblib
import os
import tensorflow as tf
from catboost import CatBoostRegressor

# Set up Flask app
app = Flask(__name__, template_folder='../frontend')

# Paths to saved models and transformers
#tf_model_path = "ensemble_tf_model.h5"
from tensorflow.keras.losses import MeanSquaredError

tf_model_path = "ensemble_tf_model.h5"
cat_model_path = "ensemble_cat_model.pkl"
scaler_path = "quantile_scaler.save"
poly_path = "poly_transformer.save"
selector_path = "feature_selector.save"

# Load models and transformers
# Load models and transformers
try:
    tf_model = tf.keras.models.load_model(
        tf_model_path,
        custom_objects={'mse': MeanSquaredError()}
    )
    cat_model = joblib.load(cat_model_path)
    scaler = joblib.load(scaler_path)
    poly = joblib.load(poly_path)
    selector = joblib.load(selector_path)

except Exception as e:
    print("Error loading model components:", e)
    tf_model = None
    cat_model = None
    scaler = None
    poly = None
    selector = None


@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if not all([tf_model, cat_model, scaler, poly, selector]):
            return jsonify({'error': 'Model or transformers not loaded'}), 500

        data = request.get_json()
        print("Received JSON Data:", data)

        # Parse input fields including 'fuel_type'
        cylinders = float(data['Cylinders'])
        displacement = float(data['Displacement'])
        horsepower = float(data['Horsepower'])
        weight = float(data['Weight'])
        acceleration = float(data['Acceleration'])
        model_year = float(data['Model Year'])
        origin = float(origin_to_numeric(data['Origin']))
        fuel_type = float(fuel_type_to_numeric(data['Fuel Type']))

        input_data = [[
            cylinders,
            displacement,
            horsepower,
            weight,
            acceleration,
            model_year,
            origin,
            fuel_type
        ]]

        input_array = np.array(input_data)
        print("Input to model:", input_array)

        # Apply preprocessing
        scaled_input = scaler.transform(input_array)
        poly_input = poly.transform(scaled_input)
        selected_input = selector.transform(poly_input)

        # Predict using both models
        tf_pred = tf_model.predict(selected_input).flatten()[0]
        cat_pred = cat_model.predict(selected_input)[0]

        # Ensemble prediction: 60% CatBoost, 40% TF
        final_pred = 0.6 * cat_pred + 0.4 * tf_pred
        final_pred = round(final_pred, 2)

        return jsonify({'predicted_mpg': final_pred})

    except Exception as e:
        print("Prediction failed with error:", e)
        return jsonify({'error': 'Prediction failed'}), 500

def origin_to_numeric(origin_str):
    origin_map = {
        'USA': 1,
        'Europe': 2,
        'Japan': 3
    }
    return origin_map.get(origin_str, 1)

def fuel_type_to_numeric(fuel_str):
    fuel_map = {
        'Gasoline': 0,
        'Diesel': 1,
        'LPG': 2
    }
    return fuel_map.get(fuel_str, 0)

if __name__ == "__main__":
    app.run(debug=True)
