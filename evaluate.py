# evaluate.py
import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# -----------------------
# Paths (FIXED)
# -----------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
METRICS_PATH = os.path.join(RESULTS_DIR, "metrics.csv")

os.makedirs(RESULTS_DIR, exist_ok=True)

# -----------------------
# Load predictions
# -----------------------
df = pd.read_csv(METRICS_PATH)

y_true = df["label"]
y_pred = df["pred"]

class_names = ["Type_1", "Type_2", "Type_3"]

# -----------------------
# Accuracy
# -----------------------
acc = accuracy_score(y_true, y_pred)
print(f"Validation Accuracy: {acc:.4f}")

# -----------------------
# Confusion Matrix
# -----------------------
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)
plt.xlabel("Predicted")
plt.ylabel("Ground Truth")
plt.title("Phase-1 CNN Area-Aware Confusion Matrix")
plt.tight_layout()

cm_path = os.path.join(RESULTS_DIR, "confusion.png")
plt.savefig(cm_path, dpi=300)
plt.close()

# -----------------------
# Classification Report
# -----------------------
report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    output_dict=True
)

report_df = pd.DataFrame(report).transpose()
report_path = os.path.join(RESULTS_DIR, "f1_report.csv")
report_df.to_csv(report_path)

print("✅ Evaluation complete")
print(f"Saved:\n- {cm_path}\n- {report_path}")
