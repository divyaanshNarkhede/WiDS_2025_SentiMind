import numpy as np
import pandas as pd
import os
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

OUTPUT_DIR = "outputs"

METRICS_FILE = os.path.join(OUTPUT_DIR, "model_metrics.json")
PERFORMANCE_CSV = os.path.join(OUTPUT_DIR, "model_performance.csv")
BARPLOT_FILE = os.path.join(OUTPUT_DIR, "model_accuracy_comparison.png")
CONFUSION_FILE = os.path.join(OUTPUT_DIR, "confusion_matrix_logreg.png")

Y_TEST_FILE = os.path.join(OUTPUT_DIR, "y_test.npy")
Y_PRED_LR_FILE = os.path.join(OUTPUT_DIR, "y_pred_logreg.npy")

print("\n--- Final Evaluation ---")

if not os.path.exists(METRICS_FILE):
    raise FileNotFoundError("model_metrics.json not found. Run modeling_evaluation.py first.")

with open(METRICS_FILE, "r") as f:
    results = json.load(f)

model_performance = results["accuracy"]

performance_df = pd.DataFrame(
    list(model_performance.items()),
    columns=["Model", "Accuracy"]
).sort_values(by="Accuracy", ascending=False)

print(performance_df)

performance_df.to_csv(PERFORMANCE_CSV, index=False)

plt.figure(figsize=(8, 5))
sns.barplot(
    x="Accuracy",
    y="Model",
    data=performance_df
)
plt.title("Model Accuracy Comparison")
plt.xlim(0, 1)
plt.tight_layout()
plt.savefig(BARPLOT_FILE)
plt.close()

if os.path.exists(Y_TEST_FILE) and os.path.exists(Y_PRED_LR_FILE):

    y_test = np.load(Y_TEST_FILE, allow_pickle=True)
    y_pred_lr = np.load(Y_PRED_LR_FILE, allow_pickle=True)

    labels = ["Negative", "Neutral", "Positive"]

    cm = confusion_matrix(y_test, y_pred_lr, labels=labels)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix (Logistic Regression)")
    plt.tight_layout()
    plt.savefig(CONFUSION_FILE)
    plt.close()

    print(f"Confusion matrix saved to: {CONFUSION_FILE}")

else:
    print(" Confusion matrix skipped (prediction file not found).")

print("\n Final evaluation completed successfully.")
print(f"Saved accuracy table to: {PERFORMANCE_CSV}")
print(f"Saved accuracy comparison plot to: {BARPLOT_FILE}")
