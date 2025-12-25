# Credit Card Fraud Detection System

This project is a Deep Learning-based solution for detecting fraudulent credit card transactions. It uses an **Autoencoder** neural network implemented in **PyTorch** to identify anomalies by analyzing reconstruction errors. The system includes a training notebook and a Flask-based web interface for real-time predictions.

##  Project Overview

- **Goal:** Detect fraudulent transactions in a highly unbalanced dataset (Credit Card Fraud Detection).
- **Method:** Anomaly Detection using an Autoencoder. The model learns to reconstruct normal transactions. Transactions with high reconstruction errors (MSE) above a dynamic threshold are classified as potentially fraudulent.
- **Interface:** A user-friendly web application to input transaction features and get an instant risk assessment.

##  Project Structure

```
├── app.py                  # Main Flask application for the web interface
├── train.ipynb             # Jupyter Notebook for data analysis, preprocessing, and model training
├── creditcard.csv          # Dataset file (input)
├── model.pkl               # Trained PyTorch model (saved artifact)
├── scaler.pkl              # Fitted StandardScaler (saved artifact)
├── templates/
│   └── index.html          # HTML template for the web UI
└── plots/                  # Generated plots during training (loss, error distribution, etc.)
```

##  Technologies Used

*   **Python 3.x**
*   **PyTorch** (Deep Learning architecture)
*   **Flask** (Web Framework)
*   **Pandas & NumPy** (Data Manipulation)
*   **Scikit-learn** (Preprocessing & Metrics)
*   **Matplotlib & Seaborn** (Visualization)

##  Installation

1.  **Clone the repository** (or download the files).
2.  **Install dependencies**:
    You can install the required packages using pip:
    ```bash
    pip install flask torch numpy pandas scikit-learn matplotlib seaborn
    ```

##  Usage

### 1. Training the Model
To train the model from scratch and generate new artifacts (`model.pkl`, `scaler.pkl`):
1.  Open `train.ipynb` in Jupyter Notebook or VS Code.
2.  Run all cells.
3.  This will:
    *   Load and preprocess `creditcard.csv`.
    *   Train the Autoencoder on normal transactions.
    *   Calculate the best threshold for fraud detection.
    *   Save `model.pkl` and `scaler.pkl`.
    *   Generate visualization plots (Loss, Error Distribution, ROC Curve).

### 2. Running the Web Application
To start the interface:
1.  Open a terminal in the project directory.
2.  Run the application:
    ```bash
    python app.py
    ```
3.  Open your browser and navigate to: `http://127.0.0.1:5000`
4.  Enter the transaction details (V1-V28, Amount, Hour) to check if a transaction is safe or fraudulent.

##  Methodology (Autoencoder)

*   **Training:** The model is trained **only on normal transactions**. It learns to compress (encoder) and reconstruct (decoder) valid data patterns.
*   **Detection:** When a fraudulent transaction is fed into the model, the reconstruction error (Difference between Input and Output) is significantly higher because the model has never seen such patterns.
*   **Threshold:** A threshold is determined automatically during training (e.g., `Mean + 3 * Std`). Any transaction with an error higher than this threshold is flagged as **Fraud**.

