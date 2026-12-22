#!/usr/bin/env python3
"""
Complete pipeline for phishing email classification.
Runs: download -> preprocess -> train -> evaluate
"""

from download_dataset import download_dataset
from preprocess import load_and_clean_data, preprocess_data
from train import train_svm
from evaluate import (
    evaluate_model,
    plot_confusion_matrix,
    plot_roc_curve,
    save_metrics_report
)
import joblib
from train import MODEL_PATH


def main():
    """Execute full ML pipeline."""
    print("=" * 60)
    print("PHISHING EMAIL CLASSIFICATION PIPELINE")
    print("=" * 60)
    
    # Step 1: Download dataset
    print("\n[1/4] Downloading dataset...")
    csv_path = download_dataset()
    
    # Step 2: Load and preprocess
    print("\n[2/4] Preprocessing data...")
    df = load_and_clean_data(csv_path)
    X_train, X_test, y_train, y_test, vectorizer = preprocess_data(df)
    
    # Step 3: Train SVM
    print("\n[3/4] Training SVM classifier...")
    svm = train_svm(X_train, y_train)
    
    # Step 4: Evaluate
    print("\n[4/4] Evaluating model...")
    y_pred, y_proba, accuracy, precision, recall, f1 = evaluate_model(svm, X_test, y_test)
    
    # Generate outputs
    plot_confusion_matrix(y_test, y_pred)
    plot_roc_curve(y_test, y_proba)
    save_metrics_report(y_test, y_pred, accuracy, precision, recall, f1)
    
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"Model saved: {MODEL_PATH}")
    print(f"Check 'plots/' for visualizations")
    print(f"Check 'reports/' for metrics report")


if __name__ == "__main__":
    main()
