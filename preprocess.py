import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import os

# Constants
DATA_DIR = "data"
CSV_PATH = os.path.join(DATA_DIR, "Phishing_Email.csv")
MODELS_DIR = "models"
VECTORIZER_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib")


def load_and_clean_data(csv_path: str) -> pd.DataFrame:
    """Load CSV and drop unnecessary columns."""
    df = pd.read_csv(csv_path)
    
    # Drop the unnamed index column
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    
    # Drop any rows with missing values
    df = df.dropna()
    
    print(f"Loaded {len(df)} samples")
    print(f"Columns: {df.columns.tolist()}")
    print(f"Label distribution:\n{df['Email Type'].value_counts()}")
    
    return df


def preprocess_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """
    Preprocess the dataset:
    - Encode labels (Safe Email=0, Phishing Email=1)
    - Vectorize text using TF-IDF
    - Split into train/test sets
    Returns: X_train, X_test, y_train, y_test, vectorizer
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Encode labels: Safe Email -> 0, Phishing Email -> 1
    df["label"] = df["Email Type"].map({"Safe Email": 0, "Phishing Email": 1})
    
    # Split data
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["Email Text"],
        df["label"],
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"]
    )
    
    # TF-IDF vectorization
    vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)
    
    # Save vectorizer for later use
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"Vectorizer saved to {VECTORIZER_PATH}")
    
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Test samples: {X_test.shape[0]}")
    print(f"Feature dimension: {X_train.shape[1]}")
    
    return X_train, X_test, y_train, y_test, vectorizer


if __name__ == "__main__":
    df = load_and_clean_data(CSV_PATH)
    X_train, X_test, y_train, y_test = preprocess_data(df)
