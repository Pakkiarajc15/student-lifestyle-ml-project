"""Student Lifestyle ML Project — interactive six-section final report.
Run from repository root: python -m streamlit run dashboard.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Student Lifestyle | ML Report", page_icon="🎓", layout="wide")
ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "Data" / "student_lifestyle_dataset.csv"
FEATURES = ["Study_Hours_Per_Day", "Extracurricular_Hours_Per_Day", "Sleep_Hours_Per_Day", "Social_Hours_Per_Day", "Study_Sleep_Ratio"]
ACTIVITIES = ["Study_Hours_Per_Day", "Extracurricular_Hours_Per_Day", "Sleep_Hours_Per_Day", "Social_Hours_Per_Day", "Physical_Activity_Hours_Per_Day"]
STRESS_ORDER = ["Low", "Moderate", "High"]

@st.cache_data
def load_data():
    if not DATA_FILE.is_file():
        raise FileNotFoundError(f"Dataset not found at {DATA_FILE}. Place the CSV in the Data folder.")
    return pd.read_csv(DATA_FILE)

@st.cache_resource
def train_models():
    # Full dataset only: dashboard filters never alter model evaluation.
    df = load_data().copy()
    df["Study_Sleep_Ratio"] = df["Study_Hours_Per_Day"] / df["Sleep_Hours_Per_Day"].clip(lower=0.1)
    X_train, X_test, y_train, y_test = train_test_split(df[FEATURES], df["GPA"], test_size=0.2, random_state=42)
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(X_train)
    test_scaled = scaler.transform(X_test)
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
    }
    rows, predictions = [], {}
    for name, model in models.items():
        model.fit(train_scaled, y_train)
        pred = model.predict(test_scaled)
        predictions[name] = pred
        rows.append({"Model": name, "MAE": mean_absolute_error(y_test, pred),
                     "RMSE": np.sqrt(mean_squared_error(y_test, pred)), "R²": r2_score(y_test, pred)})
    importance = pd.DataFrame({"Feature": FEATURES, "Importance": models["Random Forest"].feature_importances_}).sort_values("Importance", ascending=False)
    return pd.DataFrame(rows), y_test.to_numpy(), predictions, importance

st.title("🎓 Student Lifestyle & GPA Prediction")
st.caption("Interactive final report · 2,000-record Student Lifestyle Dataset · Python, EDA and machine learning")
try:
    df = load_data()
except Exception as exc:
    st.error(str(exc))
    st.stop()

sections = ["1. Introduction", "2. Cleaning & Preprocessing", "3. EDA & Insights", "4. Models & Evaluation", "5. Conclusion", "6. References"]
section = st.sidebar.radio("Report sections", sections)
st.sidebar.divider()
st.sidebar.caption("Filters apply to exploratory charts only, not the fixed 80/20 model evaluation.")
selected_stress = st.sidebar.multiselect("Stress levels", STRESS_ORDER, default=STRESS_ORDER)
min_study, max_study = float(df["Study_Hours_Per_Day"].min()), float(df["Study_Hours_Per_Day"].max())
study_range = st.sidebar.slider("Daily study hours", min_study, max_study, (min_study, max_study), step=0.1)
filtered = df[df["Stress_Level"].isin(selected_stress) & df["Study_Hours_Per_Day"].between(*study_range)]

if section == sections[0]:
    st.header("1. Introduction")
    st.write("**Research question:** How are student lifestyle activities associated with GPA, and how accurately can GPA be predicted using those measurements?")
    st.write("The project validates student lifestyle data, explores stress and time allocation, engineers a study-to-sleep ratio, and compares Linear Regression with Random Forest Regressor.")
    a, b, c = st.columns(3)
    a.metric("Student records", f"{len(df):,}")
    b.metric("Original variables", len(df.columns))
    c.metric("Prediction target", "GPA")
    st.subheader("Data dictionary")
    st.dataframe(pd.DataFrame({"Column": df.columns, "Type": df.dtypes.astype(str).values}), hide_index=True, use_container_width=True)
    st.info("The dataset does not include a direct loneliness measurement. Social hours should not be treated as a loneliness label.")

elif section == sections[1]:
    st.header("2. Data Cleaning & Preprocessing")
    missing = int(df.isna().sum().sum())
    dup = int(df.duplicated().sum())
    dup_ids = int(df["Student_ID"].duplicated().sum())
    invalid_gpa = int((~df["GPA"].between(0, 4)).sum())
    invalid_hours = int((~df[ACTIVITIES].ge(0).all(axis=1) | ~df[ACTIVITIES].le(24).all(axis=1)).sum())
    invalid_totals = int((~np.isclose(df[ACTIVITIES].sum(axis=1), 24, atol=0.01)).sum())
    invalid_stress = int((~df["Stress_Level"].isin(STRESS_ORDER)).sum())
    st.dataframe(pd.DataFrame({"Validation": ["Missing values", "Duplicate rows", "Duplicate student IDs", "Invalid GPA", "Invalid activity hours", "Daily totals not 24h", "Invalid stress categories"], "Count": [missing, dup, dup_ids, invalid_gpa, invalid_hours, invalid_totals, invalid_stress]}), hide_index=True, use_container_width=True)
    st.write("**Cleaning decision:** Records were checked, but no values were deleted or imputed when all checks passed.")
    st.subheader("Preprocessing methodology")
    st.markdown("**Feature engineering:** `Study_Sleep_Ratio = Study_Hours_Per_Day / max(Sleep_Hours_Per_Day, 0.1)` to avoid division by zero.\n\n**Feature selection:** Study, extracurricular, sleep and social hours plus study/sleep ratio. We omit `Student_ID`, `Stress_Level` and physical activity in this baseline. The five original activity durations sum to 24 hours, so one activity is redundant for a linear model.\n\n**Train/test split:** 80% (1,600) training, 20% (400) testing, `random_state=42`.\n\n**Scaling:** `StandardScaler` is fitted on training features only, then applied to test features to avoid leakage.")
    st.code("X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)\nscaler = StandardScaler()\nX_train_scaled = scaler.fit_transform(X_train)\nX_test_scaled = scaler.transform(X_test)", language="python")

elif section == sections[2]:
    st.header("3. Exploratory Data Analysis & Insights")
    st.caption(f"Showing {len(filtered):,} of {len(df):,} records based on sidebar filters. All correlations below are recalculated for this filtered subset.")
    if filtered.empty:
        st.warning("No students match the filters. Broaden the selection.")
        st.stop()
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(data=filtered, x="GPA", bins=20, kde=len(filtered) > 2, ax=ax)
        ax.set_title("GPA distribution")
        st.pyplot(fig); plt.close(fig)
    with right:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.countplot(data=filtered, x="Stress_Level", order=STRESS_ORDER, ax=ax)
        ax.set_title("Stress distribution")
        st.pyplot(fig); plt.close(fig)
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.scatterplot(data=filtered, x="Study_Hours_Per_Day", y="GPA", alpha=0.5, ax=ax)
        ax.set_title("Study hours vs GPA")
        st.pyplot(fig); plt.close(fig)
    with right:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(data=filtered, x="Stress_Level", y="GPA", order=STRESS_ORDER, ax=ax)
        ax.set_title("GPA by stress category")
        st.pyplot(fig); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5))
    corr = filtered[ACTIVITIES + ["GPA"]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Pearson correlation heatmap")
    st.pyplot(fig); plt.close(fig)
    st.subheader("Correlations with GPA (current filter)")
    st.dataframe(corr["GPA"].drop("GPA").sort_values(ascending=False).rename("Pearson r"), use_container_width=True)
    st.write("**Full-dataset observations:** Study hours correlate positively with GPA (r ≈ 0.734); high stress occurs in 1,029 of 2,000 records (51.45%). These are associations, not causal effects. Filtered correlations may differ.")

elif section == sections[3]:
    st.header("4. Machine Learning Models & Evaluation")
    st.write("Models are trained and evaluated using the **full, unfiltered dataset** and the same 80/20 split. Changing the sidebar filters does not change these results.")
    with st.spinner("Training reproducible models on first load..."):
        metrics, actual, predictions, importance = train_models()
    st.subheader("Model comparison")
    st.dataframe(metrics.style.format({"MAE": "{:.4f}", "RMSE": "{:.4f}", "R²": "{:.4f}"}), hide_index=True, use_container_width=True)
    st.success("Linear Regression has the lower MAE and RMSE and the higher R² in this test split.")
    selected_model = st.selectbox("Inspect model predictions", list(predictions))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(actual, predictions[selected_model], alpha=0.45)
    lo = min(actual.min(), predictions[selected_model].min())
    hi = max(actual.max(), predictions[selected_model].max())
    ax.plot([lo, hi], [lo, hi], "--", color="black", label="Perfect prediction")
    ax.set(xlabel="Actual GPA", ylabel="Predicted GPA", title=f"Actual vs predicted: {selected_model}")
    ax.legend()
    st.pyplot(fig); plt.close(fig)
    st.write("**MAE:** average absolute GPA error (lower is better). **RMSE:** emphasizes larger errors (lower is better). **R²:** relative improvement over a mean-only prediction baseline (higher is better).")
    st.subheader("Random Forest feature importance")
    st.bar_chart(importance.set_index("Feature")["Importance"])
    st.dataframe(importance.style.format({"Importance": "{:.4f}"}), hide_index=True, use_container_width=True)
    st.caption("Impurity-based feature importance is model-specific, may be biased by correlated predictors, and does not establish causation.")

elif section == sections[4]:
    st.header("5. Conclusion")
    st.markdown("""**Findings:** Study hours show the strongest positive correlation with GPA in this dataset (Pearson r ≈ 0.734). High stress was recorded for 1,029 students (51.45%). On 400 held-out records, Linear Regression (MAE ≈ 0.1639; RMSE ≈ 0.2052; R² ≈ 0.5491) outperformed Random Forest (MAE ≈ 0.1829; RMSE ≈ 0.2278; R² ≈ 0.4442). Random Forest assigned its highest importance to study hours (≈ 59.3%).

**Interpretation:** Lifestyle measurements contain useful predictive information, but the models leave substantial GPA variation unexplained. Correlation and feature importance do not demonstrate causation.

**Limitations:** One train/test split, no cross-validation or hyperparameter tuning, possible dependence among activity-hour variables, and dataset provenance/representativeness not independently verified. Social hours do not measure loneliness.

**Future work:** Cross-validation, baseline model comparisons, hyperparameter tuning, feature ablations, external validation, and investigation of additional academic and socioeconomic variables.""")

else:
    st.header("6. References")
    st.markdown("""1. [Student Lifestyle Dataset — Kaggle](https://www.kaggle.com/datasets/steve1215rogg/student-lifestyle-dataset) — dataset source.\n2. [Pandas documentation](https://pandas.pydata.org/docs/) — data ingestion and inspection.\n3. [NumPy documentation](https://numpy.org/doc/) — numerical validation.\n4. [Matplotlib documentation](https://matplotlib.org/stable/) — charts.\n5. [Seaborn documentation](https://seaborn.pydata.org/) — statistical plots.\n6. [Scikit-learn documentation](https://scikit-learn.org/stable/) — preprocessing, models and evaluation.\n7. [Streamlit documentation](https://docs.streamlit.io/) — interactive dashboard framework.""")
    st.subheader("Reproducibility")
    st.code("python -m pip install -r requirements.txt\npython -m streamlit run dashboard.py", language="powershell")
    st.write("Run from the project root with `Data/student_lifestyle_dataset.csv` present. GitHub repository should contain all source scripts, requirements and README instructions.")

st.divider()
st.caption("Student Lifestyle Machine Learning Project · Academic demonstration · Interpret results as associations, not causal effects")
