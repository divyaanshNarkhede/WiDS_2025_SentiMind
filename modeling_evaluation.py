import numpy as np
import os
import json

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, accuracy_score

OUTPUT_DIR = "outputs"

X_TRAIN_FILE = os.path.join(OUTPUT_DIR, "X_train_tfidf.npy")
X_TEST_FILE = os.path.join(OUTPUT_DIR, "X_test_tfidf.npy")
Y_TRAIN_FILE = os.path.join(OUTPUT_DIR, "y_train.npy")
Y_TEST_FILE = os.path.join(OUTPUT_DIR, "y_test.npy")

METRICS_FILE = os.path.join(OUTPUT_DIR, "model_metrics.json")
Y_PRED_LR_FILE = os.path.join(OUTPUT_DIR, "y_pred_logreg.npy")

print("--- Loading Features & Labels ---")

X_train_tfidf = np.load(X_TRAIN_FILE)
X_test_tfidf = np.load(X_TEST_FILE)

y_train = np.load(Y_TRAIN_FILE, allow_pickle=True)
y_test = np.load(Y_TEST_FILE, allow_pickle=True)

print(f"X_train shape: {X_train_tfidf.shape}")
print(f"X_test shape: {X_test_tfidf.shape}")

print("\n--- Training Models ---")

model_performance = {}
classification_reports = {}

def train_evaluate_model(model, name):
    print(f"\nTraining {name}...")
    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)
    
    acc = accuracy_score(y_test, y_pred)
    model_performance[name] = acc
    classification_reports[name] = classification_report(
        y_test, y_pred, output_dict=True
    )
    
    print(f"{name} Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))
    
    return y_pred

# 1. Logistic Regression
log_reg = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)
y_pred_lr = train_evaluate_model(log_reg, "Logistic Regression")

np.save(Y_PRED_LR_FILE, y_pred_lr)

# 2. Support Vector Machine
svm_model = LinearSVC(dual="auto", random_state=42)
train_evaluate_model(svm_model, "SVM")

# 3. Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
train_evaluate_model(rf_model, "Random Forest")

# 4. Gradient Boosting
gb_model = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    random_state=42
)
train_evaluate_model(gb_model, "Gradient Boosting")

results = {
    "accuracy": model_performance,
    "classification_reports": classification_reports
}

with open(METRICS_FILE, "w") as f:
    json.dump(results, f, indent=4)

print("\n Modeling & evaluation completed.")
print(f"Saved metrics to: {METRICS_FILE}")
print(f"Saved Logistic Regression predictions to: {Y_PRED_LR_FILE}")
