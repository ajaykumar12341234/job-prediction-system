import joblib
import numpy as np
import streamlit as st

st.set_page_config(page_title="Job Prediction System", page_icon="💼")

st.title("Job Role Prediction System")
st.write("Select or type your skills to predict the most suitable job role.")

# Load saved pipeline
model = joblib.load("models/job_model.pkl")

all_skills = [
    "python", "java", "javascript", "typescript", "sql", "mysql", "postgresql",
    "mongodb", "pandas", "numpy", "scikit-learn", "machine learning",
    "deep learning", "nlp", "pytorch", "tensorflow", "llm", "rag", "langchain",
    "generative ai", "fastapi", "django", "angular", "node.js", "express.js",
    "react", "spring boot", "rest api", "power bi", "tableau", "excel", "docker", "git"
]

selected_skills = st.multiselect("Choose your skills:", all_skills)
extra_skills = st.text_input("Or add custom skills (comma-separated):")

if st.button("Predict Job Role"):
    combined = selected_skills.copy()
    if extra_skills.strip():
        combined.extend([s.strip().lower() for s in extra_skills.split(",") if s.strip()])

    if not combined:
        st.warning("Please select or enter at least one skill.")
    else:
        skill_text = ", ".join(combined)
        probs = model.predict_proba([skill_text])[0]
        classes = model.classes_

        top_idx = np.argsort(probs)[::-1][:3]
        best_role = classes[top_idx[0]]
        best_conf = probs[top_idx[0]] * 100

        st.success(f"**Predicted Role:** {best_role} ({best_conf:.1f}% confidence)")
        st.subheader("Top Matches")
        for idx in top_idx:
            st.progress(float(probs[idx]), text=f"{classes[idx]}: {probs[idx]*100:.1f}%")