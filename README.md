# Phishing Email Classification

SVM-based classifier for detecting phishing emails using the HuggingFace `zefang-liu/phishing-email-dataset`.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### Full Pipeline
```bash
python main.py
```

### Individual Steps
```bash
# Download dataset
python download_dataset.py

# Preprocess data
python preprocess.py

# Train model
python train.py

# Evaluate model
python evaluate.py
```

## Outputs

- `models/` - Trained SVM classifier and TF-IDF vectorizer
- `plots/` - Confusion matrix and ROC curve
- `reports/` - Detailed metrics report

## Dataset

- Source: https://huggingface.co/datasets/zefang-liu/phishing-email-dataset
- Features: Email text
- Labels: Safe Email (0) vs Phishing Email (1)
