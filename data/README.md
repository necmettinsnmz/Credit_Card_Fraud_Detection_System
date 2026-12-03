# Dataset Instructions

This project uses the **Credit Card Fraud Detection** dataset from ULB Machine Learning Group (Kaggle).

- Source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- Size: 284,807 transactions across 2 days (492 fraudulent, ~0.172%)
- Features: `Time`, `V1`–`V28` (PCA-transformed anonymized components), `Amount`, `Class` (`0` = Normal, `1` = Fraud)

## Setup

1. Download `creditcard.csv` from Kaggle (or via `kaggle datasets download -d mlg-ulb/creditcardfraud`).
2. Place `creditcard.csv` in this directory (`data/creditcard.csv`).
3. Run training:
   ```bash
   python -m fraud_detection.train --data data/creditcard.csv --epochs 10
   ```

> `data/*.csv` is excluded from Git via `.gitignore`.
