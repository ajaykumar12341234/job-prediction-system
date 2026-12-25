import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# 1. Load & clean data
df = pd.read_csv("data/jobs_skills.csv")
df.dropna(subset=["skills", "job_role"], inplace=True)
df["skills"] = df["skills"].str.lower().str.strip()

X = df["skills"]
y = df["job_role"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 2. Define models to compare
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(probability=True, random_state=42),
}

best_name = None
best_score = -1
best_pipeline = None

# 3. Train and evaluate each model
for name, clf in models.items():
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(token_pattern=r"[^,]+")),
        ("clf", clf),
    ])
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"{name} Accuracy: {acc:.2%}")

    if acc > best_score:
        best_score = acc
        best_name = name
        best_pipeline = pipeline

# 4. Save the best pipeline
os.makedirs("models", exist_ok=True)
joblib.dump(best_pipeline, "models/job_model.pkl")
print(f"\nSaved best model: {best_name} ({best_score:.2%})")