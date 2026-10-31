
# ============================================================
# STEP 4: FEATURE ENGINEERING AND PREPROCESSING
# Student Lifestyle Machine Learning Project
# ============================================================

from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# STEP 1: LOAD DATA
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Data" / "student_lifestyle_dataset.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("Dataset loaded:", df.shape)

# STEP 2: FEATURE ENGINEERING
# Create study-to-sleep ratio, avoiding division by zero

df["Study_Sleep_Ratio"] = (
    df["Study_Hours_Per_Day"]
    / df["Sleep_Hours_Per_Day"].clip(lower=0.1)
)

print("\nNew feature created: Study_Sleep_Ratio")
print(df["Study_Sleep_Ratio"].describe())

# STEP 3: SELECT FEATURES
# Omit Student_ID (identifier), GPA (target),
# Stress_Level (not needed for this baseline model).
# Daily activity hours sum to 24, so omit one activity
# to reduce exact linear dependence among predictors.

features = [
    "Study_Hours_Per_Day",
    "Extracurricular_Hours_Per_Day",
    "Sleep_Hours_Per_Day",
    "Social_Hours_Per_Day",
    "Study_Sleep_Ratio"
]

X = df[features]
y = df["GPA"]

# STEP 4: TRAIN / TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# STEP 5: STANDARD SCALING
# Fit only on training data to prevent data leakage.

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# STEP 6: SAVE PREPROCESSED DATA

train_df = pd.DataFrame(
    X_train_scaled,
    columns=features
)
train_df["GPA"] = y_train.to_numpy()

test_df = pd.DataFrame(
    X_test_scaled,
    columns=features
)
test_df["GPA"] = y_test.to_numpy()

train_df.to_csv(
    OUTPUT_DIR / "train_preprocessed.csv",
    index=False
)

test_df.to_csv(
    OUTPUT_DIR / "test_preprocessed.csv",
    index=False
)

print("\nPreprocessing completed successfully!")
print("Training file: outputs/train_preprocessed.csv")
print("Testing file: outputs/test_preprocessed.csv")
