import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score
from imblearn.over_sampling import SMOTE

# Paths
MODEL_DIR = "model"
RESULTS_DIR = "results"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Load dataset (only a sample for speed)
print("Loading dataset...")
df = pd.read_csv("creditcard.csv")

# Take a subset (20k rows) for faster training
df = df.sample(n=20000, random_state=42)

X = df.drop("Class", axis=1)
y = df["Class"]

# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Handle imbalance (SMOTE oversampling)
print("Applying SMOTE...")
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X_scaled, y)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res, test_size=0.3, random_state=42, stratify=y_res
)

# Models to compare
models = {
    "Logistic Regression": LogisticRegression(max_iter=200, solver="liblinear"),
    "Random Forest": RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42)
}

results = {}

best_model = None
best_f1 = -1
best_name = ""

print("Training models...")
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    f1 = f1_score(y_test, preds)
    results[name] = f1
    print(f"\n{name} - F1 Score: {f1:.4f}")
    print(classification_report(y_test, preds))

    if f1 > best_f1:
        best_f1 = f1
        best_model = model
        best_name = name

# Save best model
joblib.dump(best_model, os.path.join(MODEL_DIR, "fraud_model.pkl"))

# Save results
results_df = pd.DataFrame.from_dict(results, orient="index", columns=["F1"])
results_df.to_csv(os.path.join(RESULTS_DIR, "model_comparison.csv"))

print(f"\n✅ Best model: {best_name} with F1 Score {best_f1:.4f}")
