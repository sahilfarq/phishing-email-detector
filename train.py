from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
from sklearn.utils._testing import ignore_warnings
from sklearn.exceptions import ConvergenceWarning
import joblib
import os
from preprocess import load_and_clean_data, preprocess_data, CSV_PATH

# Constants
MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "svm_classifier.joblib")


@ignore_warnings(category=ConvergenceWarning)
def train_svm(X_train, y_train, kernels: list = ["linear", "poly"], Cs: list = [1.0, 2.0], k : int = 5):
    """
    Train SVM classifier.
    Returns the trained model.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    optimal_svm = None
    optimal_parameters = None
    optimal_f_score = 0
    for kernel in kernels:
        for C in Cs:
            print(f"Validating SVM with kernel={kernel}, C={C} over {k} folds...")
            svm = SVC(kernel=kernel, C=C, probability=True, random_state=42, max_iter=1000)
            average_f_score = cross_val_score(svm, X_train, y_train, cv=k, scoring="f1_macro").mean()
            print(f"  ➤ Average F_1 score over {k} folds: {average_f_score}")
            if average_f_score > optimal_f_score:
                optimal_svm = svm
                optimal_f_score = average_f_score
                optimal_parameters = (kernel, C)
    
    print("Finished Validation")
    print(f"SVM with kernel={optimal_parameters[0]} and C ={optimal_parameters[1]} has been selected")

    print("Training model...")
    optimal_svm.fit(X_train,y_train)
    
    # Save the trained model
    joblib.dump(optimal_svm, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    
    return optimal_svm


if __name__ == "__main__":
    # Load and preprocess data
    df = load_and_clean_data(CSV_PATH)
    X_train, X_test, y_train, y_test, vectorizer = preprocess_data(df)
    
    # Train SVM
    svm = train_svm(X_train, y_train)
    
    # Quick accuracy check on train set
    train_accuracy = svm.score(X_train, y_train)
    print(f"Training accuracy: {train_accuracy:.4f}")
