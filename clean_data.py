# ============================================================
# PYTHON MIDTERM PROJECT
# Student Lifestyle, Stress and Academic Performance Analysis
# Dataset Source: Kaggle - Student Lifestyle Dataset
# ============================================================

# STEP 1: IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# STEP 2: LOAD THE DATASET

df = pd.read_csv("Data/student_lifestyle_dataset.csv")

print("Dataset loaded successfully!")

# Display first five records
print("\nFirst 5 Student Records:")
print(df.describe(include="all").to_string())

# STEP 3: UNDERSTAND THE DATASET

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types and Information:")
df.info()

print("\nDescriptive Statistics:")
print(df.describe(include="all").to_string())

# STEP 4: CREATE A COPY FOR DATA CLEANING

df_clean = df.copy()

# STEP 5: CHECK MISSING VALUES

print("\nMissing Values:")
print(df_clean.isnull().sum())

print("\nTotal Missing Values:")
print(df_clean.isnull().sum().sum())

# STEP 6: CHECK DUPLICATES

print("\nDuplicate Rows:")
print(df_clean.duplicated().sum())

print("\nDuplicate Student IDs:")
print(df_clean["Student_ID"].duplicated().sum())

# STEP 7: VALIDATE GPA VALUES

# GPA should be between 0 and 4
invalid_gpa = df_clean[
    ~df_clean["GPA"].between(0, 4)
]

print("\nInvalid GPA Records:")
print(len(invalid_gpa))

# STEP 8: VALIDATE DAILY ACTIVITY HOURS

activity_columns = [
    "Study_Hours_Per_Day",
    "Extracurricular_Hours_Per_Day",
    "Sleep_Hours_Per_Day",
    "Social_Hours_Per_Day",
    "Physical_Activity_Hours_Per_Day"
]

# Each activity must be between 0 and 24 hours
valid_activity = (
    df_clean[activity_columns].ge(0).all(axis=1)
    &
    df_clean[activity_columns].le(24).all(axis=1)
)

print("\nInvalid Activity Records:")
print((~valid_activity).sum())

# STEP 9: CHECK TOTAL DAILY HOURS

df_clean["Total_Daily_Hours"] = (
    df_clean[activity_columns].sum(axis=1)
)

# Daily activities should total approximately 24 hours
valid_total = np.isclose(
    df_clean["Total_Daily_Hours"],
    24,
    atol=0.01
)

print("\nRecords Not Totaling 24 Hours:")
print((~valid_total).sum())

# STEP 10: VALIDATE STRESS LEVELS

valid_stress_levels = ["Low", "Moderate", "High"]

invalid_stress = ~df_clean["Stress_Level"].isin(
    valid_stress_levels
)

print("\nInvalid Stress Categories:")
print(invalid_stress.sum())

# STEP 11: CHECK DATA DISTRIBUTION

print("\nStress Level Distribution:")
print(df_clean["Stress_Level"].value_counts())

print("\nAverage GPA:")
print(round(df_clean["GPA"].mean(), 2))

print("\nAverage Daily Activities:")
print(df_clean[activity_columns].mean().round(2))

# STEP 12: FINAL VALIDATION SUMMARY

print("\n========== DATA VALIDATION SUMMARY ==========")

print("Total Student Records:", len(df_clean))
print("Original Columns:", len(df.columns))
print("Missing Values:", df_clean.isnull().sum().sum())
print("Duplicate Rows:", df_clean.duplicated().sum())
print("Invalid GPA:", len(invalid_gpa))
print("Invalid Activities:", (~valid_activity).sum())
print("Invalid Daily Totals:", (~valid_total).sum())
print("Invalid Stress Levels:", invalid_stress.sum())

print("\nData validation completed successfully!")
