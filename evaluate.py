import joblib
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc,
    classification_report
)
from preprocess import load_and_clean_data, preprocess_data, CSV_PATH

# Constants
MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "svm_classifier.joblib")
PLOTS_DIR = "plots"
REPORTS_DIR = "reports"
CONFUSION_MATRIX_PATH = os.path.join(PLOTS_DIR, "confusion_matrix.png")
ROC_CURVE_PATH = os.path.join(PLOTS_DIR, "roc_curve.png")
METRICS_REPORT_PATH = os.path.join(REPORTS_DIR, "metrics_report.txt")


def evaluate_model(svm, X_test, y_test):
    """
    Evaluate the trained SVM model on test set.
    Returns predictions and probability scores.
    """
    y_pred = svm.predict(X_test)
    y_proba = svm.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    
    return y_pred, y_proba, accuracy, precision, recall, f1


def plot_confusion_matrix(y_test, y_pred):
    """Generate and save confusion matrix plot."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    
    cm = confusion_matrix(y_test, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=["Safe", "Phishing"],
           yticklabels=["Safe", "Phishing"],
           title="Confusion Matrix",
           ylabel="True Label",
           xlabel="Predicted Label")
    
    # Add text annotations
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                   ha="center", va="center",
                   color="white" if cm[i, j] > thresh else "black")
    
    fig.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=150, bbox_inches='tight')
    print(f"Confusion matrix saved to {CONFUSION_MATRIX_PATH}")
    plt.close()


def plot_roc_curve(y_test, y_proba):
    """Generate and save ROC curve plot."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - Phishing Email Detection')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig(ROC_CURVE_PATH, dpi=150, bbox_inches='tight')
    print(f"ROC curve saved to {ROC_CURVE_PATH}")
    plt.close()


def save_metrics_report(y_test, y_pred, accuracy, precision, recall, f1):
    """Save detailed metrics report to text file."""
    os.makedirs(REPORTS_DIR, exist_ok=True)
    
    report = classification_report(y_test, y_pred, target_names=["Safe", "Phishing"])
    
    with open(METRICS_REPORT_PATH, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("PHISHING EMAIL CLASSIFICATION - EVALUATION REPORT\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Overall Metrics:\n")
        f.write(f"  Accuracy:  {accuracy:.4f}\n")
        f.write(f"  Precision: {precision:.4f}\n")
        f.write(f"  Recall:    {recall:.4f}\n")
        f.write(f"  F1-Score:  {f1:.4f}\n\n")
        f.write("Detailed Classification Report:\n")
        f.write(report)
        f.write("\n")
    
    print(f"Metrics report saved to {METRICS_REPORT_PATH}")



if __name__ == "__main__":
    # Load data and model
    df = load_and_clean_data(CSV_PATH)
    X_train, X_test, y_train, y_test, vectorizer = preprocess_data(df)
    svm = joblib.load(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")
    
    # Evaluate
    y_pred, y_proba, accuracy, precision, recall, f1 = evaluate_model(svm, X_test, y_test)
    
    # Generate plots and reports
    plot_confusion_matrix(y_test, y_pred)
    plot_roc_curve(y_test, y_proba)
    save_metrics_report(y_test, y_pred, accuracy, precision, recall, f1)
    
    print("\nEvaluation complete!")
