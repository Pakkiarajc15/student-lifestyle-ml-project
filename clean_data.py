import pandas as pd
import numpy as np

def clean_student_lifestyle_data(file_path):
    """
    Loads, cleans, validates, and preprocesses the Student Lifestyle Dataset 
    for downstream group project analysis and machine learning tasks.
    """
    
    # ==========================================
    # 1. Data Ingestion & Structural Inspection
    # ==========================================
    print("=== 1. Data Ingestion & Structural Inspection ===")
    df = pd.read_csv(file_path)
    
    print(f"Initial Dataset Shape: {df.shape}")
    print("\nDataset Info & Data Types:")
    print(df.info())
    print("\nFirst 5 Rows of Raw Data:")
    print(df.head())
    
    # ==========================================
    # 2. Missing & Duplicate Values
    # ==========================================
    print("\n=== 2. Handling Missing & Duplicate Values ===")
    initial_rows = len(df)
    duplicate_count = df.duplicated().sum()
    print(f"Duplicate rows detected: {duplicate_count}")
    
    # Remove duplicate rows to ensure data integrity
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Removed {duplicate_count} duplicate rows.")
    
    print("\nMissing values per column before imputation:")
    print(df.isnull().sum())
    
    # Impute missing numerical values with median
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"Imputed missing values in numerical column '{col}' with median: {median_val}")
            
    # Impute missing categorical values with mode
    for col in df.select_dtypes(include=['object']).columns:
        if df[col].isnull().sum() > 0:
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            print(f"Imputed missing values in categorical column '{col}' with mode: {mode_val}")

    # ==========================================
    # 3. Outlier Detection & Logical Validation
    # ==========================================
    print("\n=== 3. Outlier Detection & Logical Validation ===")
    
    # Drop unique identifier columns if present to prevent data leakage in modeling
    if 'Student_ID' in df.columns:
        df = df.drop(columns=['Student_ID'])
        print("Dropped 'Student_ID' column to prevent identifier leakage.")
        
    # Domain Logic Check: Total daily time-use hours cannot exceed 24 hours
    time_columns = [
        'Study_Hours_Per_Day', 
        'Extracurricular_Hours_Per_Day', 
        'Sleep_Hours_Per_Day', 
        'Social_Hours_Per_Day', 
        'Physical_Activity_Hours_Per_Day'
    ]
    
    valid_time_cols = [col for col in time_columns if col in df.columns]
    if valid_time_cols:
        df['Total_Daily_Hours'] = df[valid_time_cols].sum(axis=1)
        invalid_hours_mask = df['Total_Daily_Hours'] > 24.0
        invalid_count = invalid_hours_mask.sum()
        
        print(f"Records exceeding 24 hours in a single day: {invalid_count}")
        # Filter out logically impossible records (> 24 hours total)
        df = df[~invalid_hours_mask].drop(columns=['Total_Daily_Hours'])

    # Valid GPA boundary check (Standard academic scale: 0.0 to 4.0)
    if 'GPA' in df.columns:
        invalid_gpa_mask = (df['GPA'] < 0.0) | (df['GPA'] > 4.0)
        invalid_gpa_count = invalid_gpa_mask.sum()
        print(f"Records with out-of-bounds GPA (< 0.0 or > 4.0): {invalid_gpa_count}")
        
        # Filter out invalid GPA rows
        df = df[~invalid_gpa_mask]

    # ==========================================
    # 4. Feature Formatting & Export
    # ==========================================
    print("\n=== 4. Feature Formatting & Export ===")
    
    # Standardize column names to lowercase snake_case for clean integration
    df.columns = df.columns.str.strip().str.lower()
    
    # Apply Ordinal Encoding to 'stress_level'
    stress_col = 'stress_level'
    if stress_col in df.columns:
        # Standardize string formatting before mapping
        df[stress_col] = df[stress_col].astype(str).str.strip().str.capitalize()
        stress_mapping = {'Low': 0, 'Moderate': 1, 'High': 2}
        df[stress_col] = df[stress_col].map(stress_mapping)
        print("Successfully mapped 'stress_level' ordinal categories to numerical values (Low: 0, Moderate: 1, High: 2).")

    print(f"\nFinal Cleaned Dataset Shape: {df.shape}")
    
    # Export cleaned dataset for your teammates to use in EDA and Machine Learning
    output_filename = 'student_lifestyle_cleaned.csv'
    df.to_csv(output_filename, index=False)
    print(f"Success! Cleaned dataset exported and saved as '{output_filename}'.")
    
    return df

# --- Execution Entry Point ---
if __name__ == "__main__":
    # Replace with your local file path or Kaggle download directory path
    file_path = 'student_lifestyle_dataset.csv'
    
    try:
        cleaned_data = clean_student_lifestyle_data(file_path)
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found. Please verify your file path.")