
# ============================================================
# STUDENT LIFESTYLE ML PROJECT
# STEP 3: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# STEP 1: SET FILE PATHS
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Data" / "student_lifestyle_dataset.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "charts"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# STEP 2: LOAD DATASET
df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# STEP 3: DESCRIPTIVE STATISTICS
print("\n=== Descriptive Statistics ===")
print(df.describe().to_string())

print("\n=== Stress Distribution ===")
print(df["Stress_Level"].value_counts().to_string())

# STEP 4: VISUALIZATION SETTINGS
sns.set_theme(style="whitegrid")

# CHART 1: GPA DISTRIBUTION
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="GPA", bins=20, kde=True)
plt.title("Distribution of Student GPA")
plt.xlabel("GPA")
plt.ylabel("Number of Students")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "01_gpa_distribution.png", dpi=200)
plt.close()

# CHART 2: STRESS LEVEL DISTRIBUTION
plt.figure(figsize=(8, 5))
sns.countplot(
    data=df,
    x="Stress_Level",
    order=["Low", "Moderate", "High"]
)
plt.title("Distribution of Student Stress Levels")
plt.xlabel("Stress Level")
plt.ylabel("Number of Students")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "02_stress_distribution.png", dpi=200)
plt.close()

# CHART 3: STUDY HOURS VS GPA
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="Study_Hours_Per_Day",
    y="GPA",
    alpha=0.5
)
plt.title("Study Hours vs GPA")
plt.xlabel("Study Hours per Day")
plt.ylabel("GPA")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "03_study_hours_vs_gpa.png", dpi=200)
plt.close()

# CHART 4: GPA BY STRESS LEVEL
plt.figure(figsize=(8, 5))
sns.boxplot(
    data=df,
    x="Stress_Level",
    y="GPA",
    order=["Low", "Moderate", "High"]
)
plt.title("GPA by Stress Level")
plt.xlabel("Stress Level")
plt.ylabel("GPA")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "04_gpa_by_stress.png", dpi=200)
plt.close()

# CHART 5: CORRELATION HEATMAP
numeric_columns = [
    "Study_Hours_Per_Day",
    "Extracurricular_Hours_Per_Day",
    "Sleep_Hours_Per_Day",
    "Social_Hours_Per_Day",
    "Physical_Activity_Hours_Per_Day",
    "GPA"
]

plt.figure(figsize=(10, 7))
sns.heatmap(
    df[numeric_columns].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Between Lifestyle Factors and GPA")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "05_correlation_heatmap.png", dpi=200)
plt.close()

# STEP 5: CORRELATIONS WITH GPA
print("\n=== Correlations with GPA ===")
correlations = (
    df[numeric_columns]
    .corr()["GPA"]
    .sort_values(ascending=False)
)
print(correlations.to_string())

print("\nEDA completed successfully!")
print("Charts saved to:", OUTPUT_DIR)
