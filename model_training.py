
# ============================================================
# STEP 5: MACHINE LEARNING MODEL TRAINING
# Student Lifestyle and Academic Performance Project
# ============================================================

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# STEP 1: FILE PATHS
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
CHART_DIR = OUTPUT_DIR / "charts"

CHART_DIR.mkdir(parents=True, exist_ok=True)

# STEP 2: LOAD PREPROCESSED DATA
train_df = pd.read_csv(OUTPUT_DIR / "train_preprocessed.csv")
test_df = pd.read_csv(OUTPUT_DIR / "test_preprocessed.csv")

X_train = train_df.drop(columns=["GPA"])
y_train = train_df["GPA"]

X_test = test_df.drop(columns=["GPA"])
y_test = test_df["GPA"]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# STEP 3: INITIALIZE MODELS
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )
}

results = []
predictions = {}

# STEP 4: TRAIN AND EVALUATE
for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    predictions[name] = y_pred

    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2: {r2:.4f}")

# STEP 5: COMPARE MODELS
results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

# STEP 6: ACTUAL VS PREDICTED GPA
for name, y_pred in predictions.items():

    plt.figure(figsize=(7, 5))

    plt.scatter(y_test, y_pred, alpha=0.5)

    plt.plot([0, 4], [0, 4], "r--")

    plt.xlabel("Actual GPA")
    plt.ylabel("Predicted GPA")
    plt.title(f"Actual vs Predicted GPA - {name}")

    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig(
        CHART_DIR / f"{filename}_predictions.png",
        dpi=200
    )

    plt.show()

# STEP 7: RANDOM FOREST FEATURE IMPORTANCE
rf_model = models["Random Forest"]

importance_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": rf_model.feature_importances_
}).sort_values("Importance", ascending=False)

print("\n========== FEATURE IMPORTANCE ==========")
print(importance_df.to_string(index=False))

importance_df.to_csv(
    OUTPUT_DIR / "feature_importance.csv",
    index=False
)

plt.figure(figsize=(9, 5))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.gca().invert_yaxis()
plt.xlabel("Feature Importance")
plt.title("Random Forest Feature Importance")
plt.tight_layout()

plt.savefig(
    CHART_DIR / "random_forest_feature_importance.png",
    dpi=200
)

plt.show()

print("\nModel training and evaluation completed!")

# ====================================================
# RANDOM FOREST FEATURE IMPORTANCE
# ====================================================

import pandas as pd
import matplotlib.pyplot as plt

rf_model = models["Random Forest"]

importance_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": rf_model.feature_importances_
}).sort_values(
    by="Importance",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========")
print(importance_df.to_string(index=False))

# Save results
importance_df.to_csv(
    OUTPUT_DIR / "feature_importance.csv",
    index=False
)

# Display chart
plt.figure(figsize=(9, 5))
plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)
plt.gca().invert_yaxis()
plt.title("Random Forest Feature Importance")
plt.xlabel("Importance Score")
plt.tight_layout()

plt.savefig(
    CHART_DIR / "random_forest_feature_importance.png",
    dpi=200
)

plt.show()