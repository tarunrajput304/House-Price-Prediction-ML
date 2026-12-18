
# ==========================================
# HOUSE PRICE PREDICTION
# DATA PREPROCESSING AND MODEL TRAINING
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Step 1: Load the dataset
print("Loading dataset...")

df = pd.read_csv("dataset/california_housing.csv")

# Step 2: Select input and output variables
X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

feature_names = X.columns.tolist()

print("\nInput Features:")
print(feature_names)

print("\nTarget Variable: MedHouseVal")

# Step 3: Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# Step 4: Create Linear Regression model
linear_model = Pipeline([
    ("scaler", StandardScaler()),
    ("regressor", LinearRegression())
])

# Train Linear Regression
print("\nTraining Linear Regression...")

linear_model.fit(X_train, y_train)

# Step 5: Create Random Forest model
random_forest_model = RandomForestRegressor(
    n_estimators=150,
    max_depth=20,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

# Train Random Forest
print("\nTraining Random Forest...")

random_forest_model.fit(X_train, y_train)

# Step 6: Make predictions
linear_predictions = linear_model.predict(X_test)

rf_predictions = random_forest_model.predict(X_test)

# Step 7: Evaluate both models
def evaluate_model(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(mean_squared_error(actual, predicted))

    r2 = r2_score(actual, predicted)

    print(f"\n{name} Results")
    print("------------------------------")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2 Score: {r2:.4f}")

    print(f"Average Error: ${mae * 100000:,.2f}")

    return {
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    }


linear_results = evaluate_model(
    "Linear Regression",
    y_test,
    linear_predictions
)

rf_results = evaluate_model(
    "Random Forest",
    y_test,
    rf_predictions
)

# Step 8: Compare model performance
results = pd.DataFrame([
    linear_results,
    rf_results
])

print("\nMODEL COMPARISON")
print(results.to_string(index=False))

results.to_csv("graphs/model_comparison.csv", index=False)

# Step 9: Select the model with the higher R2 score
if rf_results["R2 Score"] > linear_results["R2 Score"]:

    best_model = random_forest_model
    best_name = "Random Forest"
    best_predictions = rf_predictions

else:

    best_model = linear_model
    best_name = "Linear Regression"
    best_predictions = linear_predictions

print("\nBest Model:", best_name)

# Step 10: Save the trained model and feature names
model_package = {
    "model": best_model,
    "features": feature_names,
    "model_name": best_name
}

joblib.dump(
    model_package,
    "models/house_price_model.joblib"
)

print("\nModel saved successfully!")

# Step 11: Actual vs Predicted graph
plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    best_predictions,
    alpha=0.5
)

min_value = min(y_test.min(), best_predictions.min())
max_value = max(y_test.max(), best_predictions.max())

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    "r--"
)

plt.xlabel("Actual House Value")
plt.ylabel("Predicted House Value")
plt.title(f"Actual vs Predicted - {best_name}")

plt.tight_layout()
plt.savefig("graphs/actual_vs_predicted.png")
plt.show()

# Step 12: Random Forest feature importance
importance = pd.Series(
    random_forest_model.feature_importances_,
    index=feature_names
).sort_values(ascending=False)

plt.figure(figsize=(10, 6))

sns.barplot(
    x=importance.values,
    y=importance.index
)

plt.title("Random Forest Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Features")

plt.tight_layout()
plt.savefig("graphs/feature_importance.png")
plt.show()

# Step 13: Final message
print("\n================================")
print("MODEL TRAINING COMPLETED!")
print("Selected Model:", best_name)
print("================================")
