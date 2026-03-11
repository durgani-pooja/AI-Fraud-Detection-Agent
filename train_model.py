import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from imblearn.over_sampling import SMOTE
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

print("Step 1: Loading dataset...")
data = pd.read_csv(os.path.join(BASE_DIR, "dashboard", "dataset", "creditcard.csv"))
print(f"Loaded {len(data):,} transactions")

print("\nStep 2: Preparing data...")
X = data.drop("Class", axis=1)
y = data["Class"]

print("\nStep 3: Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nStep 4: Fixing imbalance with SMOTE...")
sm = SMOTE(random_state=42)
X_train, y_train = sm.fit_resample(X_train, y_train)
print(f"Done! Training samples: {len(X_train):,}")

print("\nStep 5: Training models...")
models = {
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=50, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
}

best_model = None
best_score = 0
best_name  = ""
results    = {}

for name, model in models.items():
    print(f"   Training {name}...")
    model.fit(X_train, y_train)
    score = f1_score(y_test, model.predict(X_test))
    results[name] = round(score, 4)
    print(f"   {name} F1 Score: {score:.4f}")
    if score > best_score:
        best_score = score
        best_model = model
        best_name  = name

print(f"\nBest Model: {best_name} (F1: {best_score:.4f})")

print("\nStep 6: Saving model...")
model_dir = os.path.join(BASE_DIR, "model")
os.makedirs(model_dir, exist_ok=True)
joblib.dump(best_model, os.path.join(model_dir, "fraud_model.pkl"))

results_df = pd.DataFrame(list(results.items()), columns=["Model", "F1 Score"])
results_df.to_csv(os.path.join(model_dir, "model_results.csv"), index=False)

print("Model saved successfully!")