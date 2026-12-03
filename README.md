# Credit Card Fraud Detection System

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Autoencoder-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Flask-REST%20API%20%26%20UI-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![CI](https://github.com/necmettinsnmz/Credit_Card_Fraud_Detection_System/actions/workflows/ci.yml/badge.svg)](https://github.com/necmettinsnmz/Credit_Card_Fraud_Detection_System/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An unsupervised anomaly detection system for identifying fraudulent credit card transactions using a symmetric **PyTorch Autoencoder**, served through a validated **Flask REST API** and interactive web interface with per-feature reconstruction error attribution.

---

## Architecture

```mermaid
flowchart LR
    A[Transaction Payload<br/>V1..V28, Amount, Hour] --> B[Input Validation &<br/>StandardScaler]
    B --> C[PyTorch Autoencoder<br/>30 → 64 → 32 → 16 → 32 → 64 → 30]
    C --> D[Reconstruction Error<br/>MSE]
    D --> E{MSE > Threshold?}
    E -- Yes --> F[Flag Fraud +<br/>Top-3 Feature Contributors]
    E -- No --> G[Mark Legitimate +<br/>Heuristic Risk Score]
    F --> H[Flask Web UI /<br/>POST /api/v1/predict]
    G --> H
```

### How It Works

1. **Unsupervised Training on Normal Behavior:** The autoencoder is trained exclusively on legitimate (`Class = 0`) transactions (90% split), compressing 30 standardized features (`V1`–`V28`, `Amount`, `Hour`) into a 16-dimensional bottleneck and reconstructing them back.
2. **Anomaly Scoring via Reconstruction Error:** Fraudulent patterns deviate from the learned manifold of normal spending, yielding higher Mean Squared Error (MSE) between the scaled input vector and its reconstruction.
3. **Threshold Calibration:** The decision boundary is calibrated from training reconstruction errors using $\mu + 3\sigma$ (`0.623133` in the shipped model artifact).
4. **Heuristic Risk Calibration & Explainability:**
   - **Risk Score:** Mapped linearly onto `[0, 100]` where `threshold` corresponds to `50%` and `2 × threshold` saturates at `100%` (heuristic scale for triage, not a calibrated posterior probability).
   - **Explainability Layer:** Each prediction decomposes the total reconstruction MSE across all 30 features and returns the **top 3 contributing features** with their percentage share of the anomaly score.

---

## Validation Results

Evaluated on the held-out validation split containing **28,432 normal transactions** and all **492 fraudulent transactions** from the ULB Credit Card Fraud dataset:

| Metric | Value | Notes |
| --- | --- | --- |
| **ROC-AUC** | **0.95** | Computed on validation reconstruction MSE |
| **Recall (Fraud)** | **81.1%** | 399 TP / (399 TP + 93 FN) |
| **Precision (Fraud)** | **74.6%** | 399 TP / (399 TP + 136 FP) |
| **Specificity (Normal)** | **99.5%** | 28,296 TN / (28,296 TN + 136 FP) |

<details>
<summary>View Training & Evaluation Plots</summary>

| Training Loss Curve | Error Distribution (Log Scale) |
| :---: | :---: |
| ![Loss Curve](assets/loss_graph.png) | ![Error Distribution](assets/error_distribution.png) |

| Confusion Matrix | ROC Curve |
| :---: | :---: |
| ![Confusion Matrix](assets/confusion_matrix.png) | ![ROC Curve](assets/roc_curve.png) |

</details>

---

## Project Structure

```text
├── .github/workflows/ci.yml        # Ruff lint + Pytest CI pipeline
├── assets/                         # Training & evaluation plots
├── data/
│   └── README.md                   # Kaggle dataset setup instructions
├── models/
│   ├── autoencoder.pt              # PyTorch state_dict weights
│   ├── scaler.pkl                  # Fitted scikit-learn StandardScaler
│   └── metadata.json               # Threshold, feature schema, and metrics
├── notebooks/
│   └── train.ipynb                 # Exploratory training notebook
├── src/fraud_detection/
│   ├── __init__.py
│   ├── config.py                   # Paths, feature schema, metadata loaders
│   ├── model.py                    # PyTorch Autoencoder architecture
│   ├── preprocessing.py            # Hour feature engineering, splits, validation
│   ├── predictor.py                # FraudPredictor (single/batch + explainability)
│   ├── train.py                    # Reproducible training CLI
│   └── web.py                      # Flask app factory (UI + REST API)
├── templates/
│   └── index.html                  # Interactive web dashboard
├── tests/                          # Unit & API integration tests
├── app.py                          # WSGI entrypoint (gunicorn app:app)
├── Dockerfile                      # CPU container image
├── pyproject.toml                  # Package metadata & tool configuration
├── requirements.txt                # Runtime dependencies
└── requirements-dev.txt            # Development & training dependencies
```

---

## Quickstart

### 1. Local Setup

```bash
git clone https://github.com/necmettinsnmz/Credit_Card_Fraud_Detection_System.git
cd Credit_Card_Fraud_Detection_System

python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate

pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

### 2. Run the Web UI & API

```bash
python app.py
# Or using the installed script:
fraud-serve
```

Open `http://127.0.0.1:5000` in your browser to test transactions interactively via the web form or simulation buttons.

### 3. Docker

```bash
docker build -t fraud-detection .
docker run -p 5000:5000 fraud-detection
```

---

## REST API

### Health Check

```bash
curl http://127.0.0.1:5000/health
```

### Score a Transaction (`POST /api/v1/predict`)

All 30 features (`V1`–`V28`, `Amount >= 0`, `0 <= Hour <= 23`) are required and validated; invalid payloads return `400 Bad Request`.

```bash
curl -X POST http://127.0.0.1:5000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "V1": -1.3598, "V2": -0.0728, "V3": 2.5363, "V4": 1.3782,
    "V5": -0.3383, "V6": 0.4624, "V7": 0.2396, "V8": 0.0987,
    "V9": 0.3638, "V10": 0.0908, "V11": -0.5516, "V12": -0.6178,
    "V13": -0.9914, "V14": -0.3112, "V15": 1.4682, "V16": -0.4704,
    "V17": 0.2080, "V18": 0.0258, "V19": 0.4040, "V20": 0.2514,
    "V21": -0.0183, "V22": 0.2778, "V23": -0.1105, "V24": 0.0669,
    "V25": 0.1285, "V26": -0.1891, "V27": 0.1336, "V28": -0.0211,
    "Amount": 149.62,
    "Hour": 0
  }'
```

Example response:

```json
{
  "is_fraud": false,
  "reconstruction_error": 0.184215,
  "risk_score": 14.78,
  "threshold": 0.623133,
  "top_contributing_features": [
    { "feature": "V14", "squared_error": 0.9124, "contribution_pct": 16.51 },
    { "feature": "V4", "squared_error": 0.7401, "contribution_pct": 13.39 },
    { "feature": "Amount", "squared_error": 0.5832, "contribution_pct": 10.55 }
  ]
}
```

---

## Training from Scratch

1. Download `creditcard.csv` as described in [data/README.md](data/README.md).
2. Install training extras (`pip install -e ".[train]"`) and run:

```bash
python -m fraud_detection.train --data data/creditcard.csv --epochs 10
```

This writes updated `models/autoencoder.pt`, `models/scaler.pkl`, `models/metadata.json`, and refreshed evaluation plots in `assets/`.

---

## Testing & Linting

```bash
ruff check .
pytest -q
```

---

## Limitations & Future Work

- **Threshold Calibration:** The $\mu + 3\sigma$ rule is unsupervised and assumes approximate normality of training errors; tuning the cutoff on a Precision-Recall curve (maximizing $F_\beta$ or meeting a false-positive budget) is recommended for production.
- **Supervised Benchmarking:** Comparing reconstruction-based detection against supervised baselines (e.g., XGBoost / LightGBM with class weighting or focal loss) when labeled fraud data is available.
- **Experiment Tracking & Drift Monitoring:** Integrating MLflow for run tracking and monitoring feature distribution drift (`Hour`, `Amount`, PCA components) over time.
- **Probability Calibration:** Replacing the heuristic linear risk percentage with Platt scaling or isotonic regression on held-out validation scores.

---

## Dataset Citation

Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson, and Gianluca Bontempi. *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE Symposium Series on Computational Intelligence (SSCI), 2015. Available on [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

---

## License

This project is licensed under the [MIT License](LICENSE).

## Author

**Necmettin Sönmez** — [GitHub](https://github.com/necmettinsnmz) · [sonmezn232@gmail.com](mailto:sonmezn232@gmail.com)
