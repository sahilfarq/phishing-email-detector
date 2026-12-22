#!/usr/bin/env python3
"""
Demo script for phishing email classification.
Loads trained SVM model and makes predictions on demo data with verbose output.
"""

import pandas as pd
import joblib
import os
from evaluate import evaluate_model
from datetime import datetime

# File paths
MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "svm_classifier.joblib")
VECTORIZER_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib")
DEMO_DATA_PATH = "demo/data.csv"


def print_header(text):
    """Print a formatted header."""
    print("\n" + "=" * 80)
    print(f"  {text}")
    print("=" * 80)


def print_step(step_num, total_steps, description):
    """Print a step indicator."""
    print(f"\n{'─' * 80}")
    print(f"[STEP {step_num}/{total_steps}] {description}")
    print(f"{'─' * 80}")


def print_substep(description):
    """Print a substep."""
    print(f"  ➤ {description}")


def load_demo_data(csv_path):
    """Load demo data from CSV file."""
    print_substep(f"Loading demo data from: {csv_path}")
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Demo data file not found: {csv_path}")
    
    # Read CSV without header - format is: ID, Email Text, Email Type
    # Use proper quoting and escapechar to handle multiline email text
    df = pd.read_csv(csv_path, 
                     header=None, 
                     names=["ID", "Email Text", "Email Type"],
                     quotechar='"',
                     escapechar='\\')
    
    print_substep(f"✓ Successfully loaded {len(df)} email samples")
    print_substep(f"  Columns: {', '.join(df.columns.tolist())}")
    
    # Show label distribution if available
    if "Email Type" in df.columns:
        label_counts = df["Email Type"].value_counts()
        print_substep(f"  Label distribution:")
        for label, count in label_counts.items():
            print_substep(f"    • {label}: {count}")
    return df


def load_model_and_vectorizer():
    """Load the trained SVM model and TF-IDF vectorizer."""
    print_substep(f"Loading SVM classifier from: {MODEL_PATH}")
    
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}\n"
            f"Please train the model first by running: python main.py"
        )
    
    svm = joblib.load(MODEL_PATH)
    print_substep(f"✓ Model loaded successfully")
    print_substep(f"  Model type: {type(svm).__name__}")
    
    print_substep(f"\nLoading TF-IDF vectorizer from: {VECTORIZER_PATH}")
    
    if not os.path.exists(VECTORIZER_PATH):
        raise FileNotFoundError(
            f"Vectorizer file not found: {VECTORIZER_PATH}\n"
            f"Please train the model first by running: python main.py"
        )
    
    vectorizer = joblib.load(VECTORIZER_PATH)
    print_substep(f"✓ Vectorizer loaded successfully")
    print_substep(f"  Vocabulary size: {len(vectorizer.vocabulary_)} features")
    print_substep(f"  Max features: {vectorizer.max_features}")
    
    return svm, vectorizer


def preprocess_text(email_texts, vectorizer):
    """Transform email texts using the TF-IDF vectorizer."""
    print_substep("Transforming email text into TF-IDF feature vectors...")
    
    X = vectorizer.transform(email_texts)
    
    print_substep(f"✓ Text preprocessing complete")
    print_substep(f"  Number of samples: {X.shape[0]}")
    print_substep(f"  Feature dimension: {X.shape[1]}")
    print_substep(f"  Matrix sparsity: {(1 - X.nnz / (X.shape[0] * X.shape[1])) * 100:.2f}%")
    
    return X


def make_predictions(svm, X):
    """Make predictions using the trained SVM model."""
    print_substep("Making predictions with SVM classifier...")
    
    # Get predictions (0 = Safe, 1 = Phishing)
    y_pred = svm.predict(X)
    
    # Get prediction probabilities/decision scores
    if hasattr(svm, "predict_proba"):
        y_proba = svm.predict_proba(X)
        print_substep(f"✓ Predictions complete (with probabilities)")
    elif hasattr(svm, "decision_function"):
        y_scores = svm.decision_function(X)
        print_substep(f"✓ Predictions complete (with decision scores)")
        y_proba = y_scores
    else:
        y_proba = None
        print_substep(f"✓ Predictions complete")
    
    return y_pred, y_proba


def display_results(df, y_pred, y_proba):
    """Display prediction results for each email."""
    print_substep("Analyzing prediction results...\n")
    
    label_map = {0: "Safe Email", 1: "Phishing Email"}
    
    # Count predictions
    safe_count = sum(y_pred == 0)
    phishing_count = sum(y_pred == 1)
    
    print(f"  📊 PREDICTION SUMMARY:")
    print(f"     • Safe Emails: {safe_count}")
    print(f"     • Phishing Emails: {phishing_count}")
    print(f"     • Total: {len(y_pred)}")
    
    # Display individual predictions
    print(f"\n  📧 INDIVIDUAL PREDICTIONS:")
    print(f"  {'─' * 76}")
    
    for idx, (email_text, predicted_label) in enumerate(zip(df["Email Text"], y_pred)):
        # Extract subject line
        subject_line = email_text.split('\n')[0] if '\n' in email_text else email_text[:50]
        
        # Get actual label if available
        actual_label = None
        if "Email Type" in df.columns:
            actual_label = df["Email Type"].iloc[idx]
        
        # Get confidence/score
        confidence_str = ""
        if y_proba is not None:
            if len(y_proba.shape) > 1:  # Probabilities
                confidence = y_proba[idx][predicted_label] * 100
                confidence_str = f" (confidence: {confidence:.1f}%)"
            else:  # Decision scores
                score = abs(y_proba[idx])
                confidence_str = f" (score: {score:.2f})"
        
        # Format prediction
        prediction = label_map[predicted_label]
        
        # Add emoji indicators
        emoji = "🔒" if predicted_label == 0 else "⚠️ "
        
        print(f"\n  Email #{idx + 1}:")
        print(f"    {emoji} Prediction: {prediction}{confidence_str}")
        
        if actual_label:
            match = "✓" if prediction == actual_label else "✗"
            print(f"    {match} Actual: {actual_label}")
        
        print(f"    📝 Subject: {subject_line}")


def calculate_accuracy(df, y_pred):
    """Calculate accuracy if ground truth labels are available."""
    if "Email Type" not in df.columns:
        print_substep("⚠️  Ground truth labels not available, skipping accuracy calculation")
        return None
    
    print_substep("Calculating prediction accuracy...")
    
    # Map actual labels to numeric
    label_map = {"Safe Email": 0, "Phishing Email": 1}
    y_true = df["Email Type"].map(label_map)
    
    # Calculate accuracy
    correct = sum(y_pred == y_true)
    total = len(y_pred)
    accuracy = (correct / total) * 100
    
    print_substep(f"✓ Accuracy: {accuracy:.2f}% ({correct}/{total} correct)")
    
    # Breakdown by class
    safe_correct = sum((y_pred == 0) & (y_true == 0))
    safe_total = sum(y_true == 0)
    phishing_correct = sum((y_pred == 1) & (y_true == 1))
    phishing_total = sum(y_true == 1)
    
    if safe_total > 0:
        safe_accuracy = (safe_correct / safe_total) * 100
        print_substep(f"  • Safe Email accuracy: {safe_accuracy:.2f}% ({safe_correct}/{safe_total})")
    
    if phishing_total > 0:
        phishing_accuracy = (phishing_correct / phishing_total) * 100
        print_substep(f"  • Phishing Email accuracy: {phishing_accuracy:.2f}% ({phishing_correct}/{phishing_total})")
    
    return accuracy


def main():
    """Run the demo pipeline."""
    print_header("PHISHING EMAIL CLASSIFICATION - DEMO")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # Step 1: Load demo data
        print_step(1, 5, "LOADING DEMO DATA")
        df = load_demo_data(DEMO_DATA_PATH)
        
        # Step 2: Load trained model and vectorizer
        print_step(2, 5, "LOADING TRAINED MODEL")
        svm, vectorizer = load_model_and_vectorizer()
        
        # Step 3: Preprocess text
        print_step(3, 5, "PREPROCESSING EMAIL TEXT")
        X = preprocess_text(df["Email Text"], vectorizer)
        
        # Step 4: Make predictions
        print_step(4, 5, "MAKING PREDICTIONS")
        y_pred, y_proba = make_predictions(svm, X)
            

        # Step 5: Display results
        print_step(5, 5, "DISPLAYING RESULTS")
        display_results(df, y_pred, y_proba)
        
        # Calculate accuracy if ground truth is available
        print("\n")
        accuracy = calculate_accuracy(df, y_pred)
        
        # Final summary
        print_header("DEMO COMPLETE")
        print("✓ All predictions successfully generated")
        if accuracy is not None:
            print(f"✓ Overall accuracy: {accuracy:.2f}%")
        print("=" * 80)
        
    except FileNotFoundError as e:
        print(f"\n❌ ERROR: {e}")
        print("\nPlease ensure:")
        print("  1. The demo data file exists at: demo/data.csv")
        print("  2. The trained model exists (run 'python main.py' first)")
        return 1
    
    except Exception as e:
        print(f"\n❌ UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
