import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

# =====================
# LOAD AND CLEAN DATA
# =====================
data = pd.read_csv("Housing.csv")

# Encode yes/no categorical columns
categorical_cols = ['mainroad', 'guestroom', 'basement',
                    'hotwaterheating', 'airconditioning', 'prefarea']
for col in categorical_cols:
    if col in data.columns:
        data[col] = data[col].map({'yes': 1, 'no': 0})

# Define input (X) and target (y)
features = ['area', 'bedrooms', 'bathrooms', 'stories',
            'mainroad', 'guestroom', 'basement',
            'hotwaterheating', 'airconditioning', 'parking', 'prefarea']

X = data[features]
y = data['price']

# Split data into 80% train / 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Feature scaling
scaler_X = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

# Target scaling (helps SVR with large price range)
scaler_y = StandardScaler()
y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).ravel()

# =====================
# TRAIN SVR MODELS
# =====================
models = {
    'SVR Linear': SVR(kernel='linear'),
    'SVR Polynomial': SVR(kernel='poly', degree=3),
    'SVR RBF': SVR(kernel='rbf'),
    'Ridge Regression': Ridge(alpha=1.0)
}

results = {'Model': [], 'R2 Score': [], 'MAE': [], 'RMSE': []}

for name, model in models.items():
    if 'SVR' in name:
        model.fit(X_train_scaled, y_train_scaled)
        y_pred_scaled = model.predict(X_test_scaled)
        y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
    else:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    results['Model'].append(name)
    results['R2 Score'].append(r2)
    results['MAE'].append(mae)
    results['RMSE'].append(rmse)

# Convert to DataFrame
results_df = pd.DataFrame(results)
print("\n=== Regression Model Performance ===")
print(results_df)

# =====================
# PLOT PERFORMANCE COMPARISON
# =====================
fig, ax = plt.subplots(1, 3, figsize=(15, 5))

metrics = ['R2 Score', 'MAE', 'RMSE']
for i, metric in enumerate(metrics):
    ax[i].bar(results_df['Model'], results_df[metric], color='skyblue')
    ax[i].set_title(metric)
    ax[i].tick_params(axis='x', rotation=45)

plt.suptitle("Comparison of SVR Kernels vs Ridge Regression", fontsize=14)
plt.tight_layout()
plt.show()

# =====================
# PLOT PREDICTED VS ACTUAL FOR BEST MODEL
# =====================
best_model_name = results_df.sort_values('R2 Score', ascending=False).iloc[0]['Model']
print(f"\nBest performing model: {best_model_name}")

# Retrain the best model
best_model = models[best_model_name]
if 'SVR' in best_model_name:
    best_model.fit(X_train_scaled, y_train_scaled)
    y_pred_scaled = best_model.predict(X_test_scaled)
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
else:
    best_model.fit(X_train_scaled, y_train)
    y_pred = best_model.predict(X_test_scaled)

# Plot predicted vs actual
plt.figure(figsize=(7, 6))
plt.scatter(y_test, y_pred, color='teal', alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
         'r--', lw=2)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title(f"Predicted vs Actual Prices ({best_model_name})")
plt.tight_layout()
plt.show()
