import os
import requests

# Constants
DATA_DIR = "data"
CSV_PATH = os.path.join(DATA_DIR, "Phishing_Email.csv")
HF_URL = "https://huggingface.co/datasets/zefang-liu/phishing-email-dataset/resolve/main/Phishing_Email.csv?download=true"


def download_dataset() -> str:
    """
    Ensure phishing email dataset CSV exists locally.
    Returns the local CSV path.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    
    if os.path.exists(CSV_PATH):
        print(f"Dataset already exists at {CSV_PATH}")
        return CSV_PATH
    
    print(f"Downloading dataset from HuggingFace...")
    response = requests.get(HF_URL, stream=True)
    response.raise_for_status()
    
    with open(CSV_PATH, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
    
    print(f"Dataset downloaded to {CSV_PATH}")
    return CSV_PATH


if __name__ == "__main__":
    download_dataset()
