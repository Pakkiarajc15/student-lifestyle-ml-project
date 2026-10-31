# Student Lifestyle Analysis and GPA Prediction Using Machine Learning

## 1. Project Overview

This project analyzes the relationship between college students' daily lifestyle activities, stress levels, and academic performance using Python.

The project uses Exploratory Data Analysis (EDA) and supervised machine learning to identify patterns in student behavior and predict Grade Point Average (GPA).

Two regression models are developed and evaluated:
- Linear Regression
- Random Forest Regressor

**Key Finding:** Linear Regression outperformed Random Forest on the held-out test dataset, achieving an R² score of 0.5491 and an MAE of 0.1639.

## 2. Project Objectives

- Explore relationships between lifestyle activities and GPA.
- Analyze student stress levels and daily time allocation.
- Validate dataset quality and consistency.
- Perform feature engineering and preprocessing.
- Build and compare two regression models.
- Evaluate prediction accuracy using MAE, RMSE, and R².
- Identify important features influencing model predictions.

## 3. Dataset

**Source:** [Student Lifestyle Dataset — Kaggle](https://www.kaggle.com/datasets/steve1215rogg/student-lifestyle-dataset)

The dataset contains **2,000 student records and 8 original columns**.

| Column | Description |
|---|---|
| Student_ID | Unique student identifier |
| Study_Hours_Per_Day | Daily study hours |
| Extracurricular_Hours_Per_Day | Daily extracurricular hours |
| Sleep_Hours_Per_Day | Daily sleep hours |
| Social_Hours_Per_Day | Daily social activity hours |
| Physical_Activity_Hours_Per_Day | Daily physical activity hours |
| GPA | Student grade point average |
| Stress_Level | Low, Moderate, or High |

**Target variable:** GPA

## 4. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- Visual Studio Code
- Git and GitHub

## 5. Project Structure

```text
student-lifestyle-ml-project/
├── Data/
│   └── student_lifestyle_dataset.csv
├── outputs/
│   ├── charts/
│   ├── train_preprocessed.csv
│   ├── test_preprocessed.csv
│   ├── model_comparison.csv
│   └── feature_importance.csv
├── clean_data.py
├── eda_analysis.py
├── preprocessing.py
├── model_training.py
├── student_lifestyle_analysis.ipynb
├── README.md
└── .gitignore
```

## 6. Project Workflow

### Step 1: Data Ingestion and Validation

**Script:** `clean_data.py`

The dataset was loaded using Pandas and checked for missing values, duplicate records, invalid GPA values, invalid activity durations, inconsistent daily-hour totals, and invalid stress categories.

**Validation Results:**

| Validation | Result |
|---|---:|
| Total records | 2,000 |
| Original columns | 8 |
| Missing values | 0 |
| Duplicate records | 0 |
| Duplicate student IDs | 0 |
| Invalid GPA values | 0 |
| Invalid activity records | 0 |
| Invalid daily totals | 0 |
| Invalid stress categories | 0 |

No records required removal based on these checks.

### Step 2: Exploratory Data Analysis

**Script:** `eda_analysis.py`

Five visualizations were generated:

1. GPA distribution histogram
2. Stress level distribution chart
3. Study hours versus GPA scatterplot
4. GPA by stress level boxplot
5. Correlation heatmap

**Stress Distribution:**

| Stress Level | Students | Percentage |
|---|---:|---:|
| High | 1,029 | 51.45% |
| Moderate | 674 | 33.70% |
| Low | 297 | 14.85% |

**Correlation with GPA:**

| Lifestyle Factor | Pearson Correlation |
|---|---:|
| Study Hours | +0.7345 |
| Sleep Hours | -0.0043 |
| Extracurricular Hours | -0.0322 |
| Social Hours | -0.0857 |
| Physical Activity Hours | -0.3412 |

Study hours demonstrated the strongest positive linear association with GPA.

Correlations represent associations and do not establish causation.

### Step 3: Feature Engineering and Preprocessing

**Script:** `preprocessing.py`

Two preprocessing techniques were implemented:

**Feature Engineering:** Created a `Study_Sleep_Ratio` feature by dividing daily study hours by sleep hours, using a lower denominator bound to avoid division by zero.

**Feature Scaling:** Applied `StandardScaler` to numerical predictors, fitting the scaler on training data only to prevent test-data leakage.

The model used five features:
- Study_Hours_Per_Day
- Extracurricular_Hours_Per_Day
- Sleep_Hours_Per_Day
- Social_Hours_Per_Day
- Study_Sleep_Ratio

The dataset was divided into:

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 1,600 | 80% |
| Testing | 400 | 20% |

A fixed random state of 42 was used for reproducibility.

### Step 4: Machine Learning Model Development

**Script:** `model_training.py`

Two supervised regression algorithms were trained using the same preprocessed data.

**Linear Regression:** A baseline model that estimates GPA through a linear combination of input features.

**Random Forest Regressor:** An ensemble model using 200 decision trees to capture potentially nonlinear patterns.

### Step 5: Model Evaluation

Both models were evaluated using the same held-out test dataset.

| Metric | Linear Regression | Random Forest |
|---|---:|---:|
| MAE | 0.163897 | 0.182879 |
| RMSE | 0.205187 | 0.227806 |
| R² | 0.549054 | 0.444152 |

**Best Model: Linear Regression**

Linear Regression achieved lower prediction errors and a higher R² score than Random Forest in this experiment.

Its MAE of approximately 0.164 indicates an average absolute prediction error of 0.164 GPA points.

### Step 6: Random Forest Feature Importance

| Feature | Importance |
|---|---:|
| Study_Hours_Per_Day | 59.32% |
| Social_Hours_Per_Day | 12.05% |
| Study_Sleep_Ratio | 10.92% |
| Extracurricular_Hours_Per_Day | 10.80% |
| Sleep_Hours_Per_Day | 6.90% |

Study hours were the most important feature in the trained Random Forest model.

Feature importance describes the model's reliance on input variables, not causal effects.

## 7. How to Run the Project

### Prerequisites

Install Python and create a virtual environment.

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install pandas numpy matplotlib seaborn scikit-learn jupyter ipykernel
```

Ensure the dataset is located at:

```text
Data/student_lifestyle_dataset.csv
```

Run the scripts in sequence from the project root:

```powershell
python clean_data.py
python eda_analysis.py
python preprocessing.py
python model_training.py
```

Generated charts and results are saved under the `outputs/` directory.

## 8. Key Findings

1. Study hours showed the strongest positive correlation with GPA.
2. More than half of the students were categorized as having high stress.
3. Linear Regression performed better than Random Forest on the test dataset.
4. Study hours accounted for approximately 59.3% of the Random Forest feature importance.
5. Lifestyle variables provided useful predictive information, although substantial GPA variation remained unexplained.

## 9. Limitations and Future Improvements

- The models were evaluated using one train/test split.
- The analysis is observational and does not establish causation.
- Dataset provenance and representativeness require verification.
- The five original activity-hour variables sum to 24, creating dependencies between features.
- Feature importance can be affected by correlated predictors.
- The models have not been externally validated on an independent student population.

Future improvements include cross-validation, hyperparameter tuning, alternative feature sets, comparison with baseline predictors, and evaluation on additional datasets.

## 10. Team Collaboration

This project was developed as a four-member academic group project.

Team members collaborated through GitHub and Microsoft Teams for source code, research, analysis, review, documentation, and presentation preparation.

**Team Members and Contributions:**

| Team Member | Contributions |
|---|---|
| Member 1 | To be completed |
| Member 2 | To be completed |
| Member 3 | To be completed |
| Member 4 | To be completed |

Actual contributions should be verified against GitHub commits, reviews, and team activities before final submission.

## 11. Conclusion

This project demonstrates an end-to-end machine learning workflow, including data ingestion, validation, exploratory analysis, feature engineering, preprocessing, model training, and evaluation.

Linear Regression achieved the strongest performance, with an R² of 0.5491 and an MAE of 0.1639.

The results suggest that study-related lifestyle measurements provide meaningful predictive information about GPA within this dataset. However, further testing is necessary before generalizing these findings.

## 12. References

- [Kaggle — Student Lifestyle Dataset](https://www.kaggle.com/datasets/steve1215rogg/student-lifestyle-dataset)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [NumPy Documentation](https://numpy.org/doc/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)
- [Seaborn Documentation](https://seaborn.pydata.org/)
