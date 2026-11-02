# Student Lifestyle Analysis and GPA Prediction Using Machine Learning

**Course:** MSITM 6341  
**Instructor:** Dean-Yuan Wang  
**Final deliverable:** Interactive Streamlit dashboard (six-section report)  
**Team size:** 3 students

## Team members and contributions

| Team member | Contribution |
|---|---|
| **Christopher Pakkia Raj Devasirvatham** | Code development and documentation |
| **Siyuan Yu** | Code development and document validation |
| **Zhan Shi** | Code validation and presentation |

The team consists of three members following a change in group membership. Contributions above reflect the team's stated responsibilities; GitHub history and project records provide supporting evidence of completed work.

## Project overview

This project investigates relationships between students' daily activities, stress levels, and academic performance. We analyze a Student Lifestyle Dataset and compare two supervised regression algorithms for predicting GPA: **Linear Regression** and **Random Forest Regressor**.

**Research question:** How are lifestyle activities associated with GPA, and how accurately can GPA be predicted from these measurements?

The interactive dashboard serves as the final report. It includes six sections: **Introduction; Data Cleaning & Preprocessing; Exploratory Data Analysis & Insights; Machine Learning Models & Evaluation; Conclusion; and References**.

## Dataset

**Source:** [Student Lifestyle Dataset on Kaggle](https://www.kaggle.com/datasets/steve1215rogg/student-lifestyle-dataset)

- **Records:** 2,000
- **Original columns:** 8
- **Prediction target:** `GPA`
- **Original fields:** `Student_ID`, `Study_Hours_Per_Day`, `Extracurricular_Hours_Per_Day`, `Sleep_Hours_Per_Day`, `Social_Hours_Per_Day`, `Physical_Activity_Hours_Per_Day`, `GPA`, `Stress_Level`

Place the CSV at **`Data/student_lifestyle_dataset.csv`** (capital `D`). The dashboard reads this local file; it does not download the dataset automatically.

## Repository structure

```text
student-lifestyle-ml-project/
├── Data/
│   └── student_lifestyle_dataset.csv
├── dashboard.py                 # Interactive six-section final report
├── clean_data.py                # Data quality checks
├── eda_analysis.py              # Exploratory analysis and saved charts
├── preprocessing.py             # Feature engineering and train/test files
├── model_training.py            # Model training, metrics and importance
├── student_lifestyle_analysis.ipynb  # Notebook, if retained in repository
├── requirements.txt             # Dashboard Python dependencies
├── README.md
└── outputs/                     # Generated files after running scripts
    ├── charts/
    ├── train_preprocessed.csv
    ├── test_preprocessed.csv
    ├── model_comparison.csv
    └── feature_importance.csv
```

Some generated output files may not be present until the corresponding scripts have been run. The notebook is optional if not included in the final repository.

## Quick start: run the final dashboard

**Prerequisites:** Python, Git, and a terminal (the following commands use Windows PowerShell).

1. Clone the repository and enter its folder (replace the URL with the actual repository URL):

   ```powershell
   git clone https://github.com/Pakkiarajc15/student-lifestyle-ml-project.git
   cd student-lifestyle-ml-project
   ```

2. Create a virtual environment:

   ```powershell
   python -m venv .venv
   ```

3. Install the dependencies using the environment's Python:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

4. Ensure `Data/student_lifestyle_dataset.csv` exists.

5. **Launch with Streamlit** (do not use `python dashboard.py`):

   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run dashboard.py
   ```

6. Open the local address shown in the terminal, typically **http://localhost:8501**. To stop the server, press **Ctrl+C**.

**Troubleshooting:** Warnings such as `missing ScriptRunContext` or `Session state does not function when running a script without streamlit run` usually mean `dashboard.py` was launched as an ordinary Python script instead of using the Streamlit command above.

## Dashboard guide: six required report sections

| Section | Content |
|---|---|
| **1. Introduction** | Research question, project scope, dataset overview and variables |
| **2. Data Cleaning & Preprocessing** | Validation checks, engineered study/sleep ratio, selected features, 80/20 split and standardization |
| **3. EDA & Insights** | GPA distribution, stress distribution, study-hours/GPA scatterplot, GPA by stress, correlation heatmap and interpretation |
| **4. Models & Evaluation** | Linear Regression versus Random Forest, MAE/RMSE/R², prediction comparison and Random Forest feature importance |
| **5. Conclusion** | Main findings, limitations and future improvements |
| **6. References** | Dataset and library references, reproducibility guidance |

**Interactive controls:** Use the sidebar to select stress levels and a range of study hours. These filters affect **EDA charts and filtered correlations only**. Machine learning models always train and evaluate against the **full, unfiltered dataset** so their scores remain comparable.

## Methodology and implementation

### 1. Data validation — `clean_data.py`

Pandas was used to inspect the data and verify missing values, duplicate rows and student IDs, GPA bounds, activity-hour bounds, allowed stress categories, and whether the five daily activity categories total 24 hours.

| Check | Result |
|---|---:|
| Records | 2,000 |
| Missing values | 0 |
| Duplicate records | 0 |
| Duplicate student IDs | 0 |
| Invalid GPA values | 0 |
| Invalid activity records | 0 |
| Invalid 24-hour totals | 0 |
| Invalid stress categories | 0 |

No records needed to be removed or imputed based on these checks.

### 2. Exploratory analysis — `eda_analysis.py`

We calculated descriptive statistics, compared stress categories, examined GPA distributions, and generated charts using Matplotlib and Seaborn.

- **Average GPA:** approximately 3.12
- **High stress:** 1,029 students (51.45%)
- **Moderate stress:** 674 students (33.70%)
- **Low stress:** 297 students (14.85%)
- **Study hours versus GPA correlation:** approximately **+0.7345**
- **Physical activity versus GPA correlation:** approximately **−0.3412**

These are observational associations, not evidence of cause and effect. The dataset does not directly measure loneliness.

### 3. Preprocessing — `preprocessing.py`

We created a derived feature:

```python
Study_Sleep_Ratio = Study_Hours_Per_Day / Sleep_Hours_Per_Day.clip(lower=0.1)
```

The five model inputs are `Study_Hours_Per_Day`, `Extracurricular_Hours_Per_Day`, `Sleep_Hours_Per_Day`, `Social_Hours_Per_Day`, and `Study_Sleep_Ratio`.

`Student_ID` was excluded as an identifier. Physical activity was omitted from this baseline feature set because the original daily activity variables sum to 24 hours, creating an exact dependency.

We used an **80/20 train/test split**, with `random_state=42` (**1,600 training** and **400 testing** records). `StandardScaler` was fitted only on training data and then applied to testing data to avoid test-data leakage.

### 4. Model training and evaluation — `model_training.py`

We trained **Linear Regression** and **Random Forest Regressor** (200 trees, `random_state=42`) on the same feature set and evaluated both on the same held-out test set.

| Model | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---:|---:|---:|
| **Linear Regression** | **0.163897** | **0.205187** | **0.549054** |
| Random Forest | 0.182879 | 0.227806 | 0.444152 |

**Result:** Linear Regression performed better under this evaluation, with lower prediction errors and higher R². An MAE of 0.1639 corresponds to an average absolute error of about 0.164 GPA points.

Random Forest feature importance from this experiment:

| Feature | Importance |
|---|---:|
| Study hours | 59.32% |
| Social hours | 12.05% |
| Study/sleep ratio | 10.92% |
| Extracurricular hours | 10.80% |
| Sleep hours | 6.90% |

Feature importance is model-specific and **does not establish causation**.

## Optional: run each analysis script

From the repository root, after installing dependencies and placing the CSV:

```powershell
.\.venv\Scripts\python.exe clean_data.py
.\.venv\Scripts\python.exe eda_analysis.py
.\.venv\Scripts\python.exe preprocessing.py
.\.venv\Scripts\python.exe model_training.py
```

The preprocessing script writes training and test data to `outputs/`; the model training script writes comparison and feature-importance results. EDA and model scripts generate figures in `outputs/charts/`.

## Conclusions and limitations

Study hours were the strongest individual positive correlate of GPA and the largest Random Forest feature-importance contributor in this dataset. Linear Regression achieved the best held-out test performance of the two models we compared.

Limitations include the single train/test split, possible dependencies between daily time-use features, unknown generalizability beyond the source dataset, and the fact that correlation and model importance do not establish causation. Future work could include cross-validation, hyperparameter tuning, alternative feature sets, a simple mean-prediction baseline, and external validation.

## References

- [Student Lifestyle Dataset — Kaggle](https://www.kaggle.com/datasets/steve1215rogg/student-lifestyle-dataset)
- [Streamlit documentation](https://docs.streamlit.io/)
- [Pandas documentation](https://pandas.pydata.org/docs/)
- [NumPy documentation](https://numpy.org/doc/)
- [Matplotlib documentation](https://matplotlib.org/stable/)
- [Seaborn documentation](https://seaborn.pydata.org/)
- [Scikit-learn documentation](https://scikit-learn.org/stable/)

## Submission notes

The Streamlit dashboard is the **interactive final report**, and the GitHub repository contains the application source, analysis scripts, dependencies and launch instructions. The separate Word/PDF report is not required if the dashboard satisfies the instructor's six-section rubric. Before submission, verify the exact rubric headings, repository access, dataset availability, and that another team member can launch the dashboard using the commands above.
