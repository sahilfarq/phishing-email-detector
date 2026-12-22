#!/usr/bin/env python3
"""
Demo script for phishing email classification.
Loads trained SVM model and makes predictions on demo data with verbose output.
"""

from email import message_from_file

import html2text
import joblib
import os
import sys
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


def load_document(path):
    """Load email data from eml file."""
    print_substep(f"Loading demo data from: {path}")
    
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    
    # Read CSV without header - format is: ID, Email Text, Email Type
    # Use proper quoting and escapechar to handle multiline email text
    file = open(path, "r")

    df = message_from_file(file)
    subject = None
    body = None

    if "Subject" in df.keys(): subject = df["Subject"]
  
    if df.get_content_type() == "text/plain":
        body = df.get_payload(decode=True)
    elif df.get_content_type() == "text/html":
        h = html2text.HTML2Text()
        h.ignore_links = True
        h.ignore_images = True
        h.ignore_emphasis = True
        h.ignore_tables = True
        h.ignore_mailto_links = True
        body = df.get_payload(decode=True).decode()#("utf-8")
        body = h.handle(body)

    file.close()

    print_substep(f"✓ Successfully loaded email")
    return [("Subject: " + subject + "\n\n" + body) if subject != None else ("Subject line unavailable \n" + body)]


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


def preprocess_text(email_text, vectorizer):
    """Transform email texts using the TF-IDF vectorizer."""
    print_substep("Transforming email text into TF-IDF feature vectors...")
    
    X = vectorizer.transform(email_text)
    
    print_substep(f"✓ Text preprocessing complete")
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
    
    print(f"  {'─' * 76}")
    # Extract subject line
    subject_line = df[0].split('\n')[0] if '\n' in df[0] else df[0][:50]
    # Get confidence/score
    confidence_str = ""
    if y_proba is not None:
        if len(y_proba.shape) > 1:  # Probabilities
            confidence = y_proba[0][y_pred[0]] * 100
            confidence_str = f" (confidence: {confidence:.1f}%)"
        else:  # Decision scores
            score = abs(y_proba)
            confidence_str = f" (score: {score:.2f})"
    
    # Format prediction
    prediction = label_map[y_pred[0]]
    
    # Add emoji indicators
    emoji = "🔒" if y_pred == 0 else "⚠️ "
    
    print(f"    {emoji} Prediction: {prediction}{confidence_str}")
    print(f"    📝 Subject: {subject_line}")


def main():
    """Run the demo pipeline."""
    print_header("PHISHING EMAIL CLASSIFICATION - DEMO")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # Step 1: Load email
        print_step(1, 5, "LOADING EMAIL")
        if len(sys.argv) < 2:
          print(f"Usage: python3 interface.py [path to email file]")
          exit(1)
        path = sys.argv[1]
        df = load_document(path)
        # print(f"Email: {df[0]}")
        
        # Step 2: Load trained model and vectorizer
        print_step(2, 5, "LOADING TRAINED MODEL")
        svm, vectorizer = load_model_and_vectorizer()
        
        # Step 3: Preprocess text
        print_step(3, 5, "PREPROCESSING EMAIL TEXT")
        X = preprocess_text(df, vectorizer)
        
        # Step 4: Make predictions
        print_step(4, 5, "MAKING PREDICTIONS")
        y_pred, y_proba = make_predictions(svm, X)
            

        # Step 5: Display results
        print_step(5, 5, "DISPLAYING RESULTS")
        display_results(df, y_pred, y_proba)

        print('\n')

        print("=" * 80)
        
    except FileNotFoundError as e:
        print(f"\n❌ ERROR: {e}")
        print("\nPlease ensure: The trained model exists (run 'python main.py' first)")
        return 1
    
    except Exception as e:
        print(f"\n❌ UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
