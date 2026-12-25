# Job Role Prediction System

An end-to-end Machine Learning web application that predicts the **top 3 best-matching tech job roles** along with confidence percentages based on a user's technical skills.

🔗 **Live Demo:** [Try the App on Streamlit](https://job-prediction-system-cnidrpxeixir4k3qnambta.streamlit.app)

---

## What It Does
- Allows users to select technical skills from a dropdown or enter custom comma-separated skills.
- Converts text-based skill sets into weighted numerical features using **TF-IDF Vectorization**.
- Runs a trained **Scikit-Learn classification pipeline** (`LogisticRegression`) to compute probability scores across 7 job roles.
- Displays the **#1 predicted role** and visual progress bars for the **top 3 matches**.

## Tech Stack
- **Language:** Python 3.12
- **Machine Learning / NLP:** Scikit-Learn (`TfidfVectorizer`, Logistic Regression, Random Forest, SVM), Pandas, NumPy
- **Model Persistence:** Joblib
- **Web App & Deployment:** Streamlit, Streamlit Community Cloud, Git/GitHub

## Project Structure
```text
job-prediction-system/
├── app.py                  # Streamlit web interface & inference logic
├── train.py                # Data loading, model comparison & serialization
├── data/
│   └── jobs_skills.csv     # Labeled skill-to-role dataset
├── models/
│   └── job_model.pkl       # Saved winning ML pipeline (Logistic Regression)
├── requirements.txt        # Pinned Python dependencies
└── README.md
