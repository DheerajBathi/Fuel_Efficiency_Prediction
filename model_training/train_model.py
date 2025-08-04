import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer, PolynomialFeatures
from sklearn.linear_model import LassoCV
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from catboost import CatBoostRegressor
import joblib
import warnings
warnings.filterwarnings('ignore')

# 1. Load dataset
df = pd.read_csv(r"C:\Users\Bhavya G\Desktop\BHAVYA\in-house project\fuel\extended_auto_mpg.csv")
df['horsepower'] = pd.to_numeric(df['horsepower'], errors='coerce')
df.dropna(inplace=True)
df.drop(columns=['car name'], inplace=True)

# Optional: remove noisy synthetic feature
# if 'fuel_type' in df.columns:
#     df.drop(columns=['fuel_type'], inplace=True)

fuel_mapping = {'Gasoline': 0, 'Diesel': 1, 'LPG': 2}
df['fuel_type'] = np.random.choice(list(fuel_mapping.keys()), size=len(df), p=[0.54, 0.40, 0.06])
df['fuel_type'] = df['fuel_type'].map(fuel_mapping)

# 2. Remove outliers
Q1 = df['mpg'].quantile(0.25)
Q3 = df['mpg'].quantile(0.75)
IQR = Q3 - Q1
df = df[(df['mpg'] >= Q1 - 1.5 * IQR) & (df['mpg'] <= Q3 + 1.5 * IQR)]

# 3. Split features and target
X = df.drop(columns='mpg')
y = df['mpg']

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Scaling and polynomial features
scaler = QuantileTransformer(output_distribution='normal', random_state=42)
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train_scaled)
X_test_poly = poly.transform(X_test_scaled)

# 6. Feature selection using Lasso
lasso = LassoCV(cv=5, random_state=42, max_iter=10000)
lasso.fit(X_train_poly, y_train)
selector = SelectFromModel(lasso, prefit=True)
X_train_selected = selector.transform(X_train_poly)
X_test_selected = selector.transform(X_test_poly)

# 7. TensorFlow model
model_tf = Sequential([
    Dense(128, activation='relu', input_shape=(X_train_selected.shape[1],)),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dense(1)
])
model_tf.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                 loss='mse', metrics=['mae'])
early_stop = EarlyStopping(patience=30, restore_best_weights=True)
model_tf.fit(X_train_selected, y_train,
             validation_split=0.2,
             epochs=300,
             batch_size=16,
             callbacks=[early_stop],
             verbose=0)

# TensorFlow predictions
tf_pred = model_tf.predict(X_test_selected).flatten()

# 8. CatBoost model
model_cat = CatBoostRegressor(
    iterations=300,
    learning_rate=0.05,
    depth=6,
    l2_leaf_reg=3,
    random_seed=42,
    verbose=0
)
model_cat.fit(X_train_selected, y_train)
cat_pred = model_cat.predict(X_test_selected)

# Try weighted ensemble: 60% CatBoost, 40% TensorFlow
ensemble_pred = 0.6 * cat_pred + 0.4 * tf_pred

# Final Evaluation
mse = mean_squared_error(y_test, ensemble_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, ensemble_pred)
r2 = r2_score(y_test, ensemble_pred)

print(f"\n📊 Weighted Ensemble Results (60% CatBoost + 40% TensorFlow):")
print(f"MSE: {mse:.2f}, RMSE: {rmse:.2f}, MAE: {mae:.2f}, R²: {r2:.3f}")


# 11. Save models and transformers
model_tf.save("ensemble_tf_model.h5")
joblib.dump(model_cat, "ensemble_cat_model.pkl")
joblib.dump(scaler, "quantile_scaler.save")
joblib.dump(poly, "poly_transformer.save")
joblib.dump(selector, "feature_selector.save")

