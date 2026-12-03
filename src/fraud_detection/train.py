"""Training CLI for the Credit Card Fraud Autoencoder."""

from __future__ import annotations

import argparse
import json
import logging
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import auc, confusion_matrix, precision_recall_fscore_support, roc_curve
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from fraud_detection.config import ASSETS_DIR, FEATURES, MODELS_DIR
from fraud_detection.model import Autoencoder
from fraud_detection.preprocessing import add_hour_feature, build_feature_matrix, split_train_val

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def save_plots(
    assets_dir: Path,
    epoch_losses: list[float],
    val_loss: np.ndarray,
    y_true: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Generate evaluation plots and return validation summary metrics."""
    assets_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 5))
    plt.plot(epoch_losses, label="Training Loss", color="blue", marker="o")
    plt.title("Model Training Process (Loss Curve)")
    plt.xlabel("Epochs")
    plt.ylabel("Loss (MSE)")
    plt.legend()
    plt.grid(True)
    plt.savefig(assets_dir / "loss_graph.png", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.histplot(val_loss[y_true == 0], bins=50, kde=True, color="blue", label="Normal", alpha=0.6)
    sns.histplot(val_loss[y_true == 1], bins=50, kde=True, color="red", label="Fraud", alpha=0.6)
    plt.axvline(threshold, color="black", linestyle="--", label=f"Threshold ({threshold:.4f})")
    plt.title("Error Distribution: Normal vs Fraud")
    plt.xlabel("Reconstruction Error (MSE)")
    plt.ylabel("Number of Transactions")
    plt.yscale("log")
    plt.legend()
    plt.savefig(assets_dir / "error_distribution.png", bbox_inches="tight")
    plt.close()

    y_pred = (val_loss > threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Predicted Normal", "Predicted Fraud"],
        yticklabels=["Actual Normal", "Actual Fraud"],
    )
    plt.title("Confusion Matrix")
    plt.ylabel("Actual Label")
    plt.xlabel("Model Prediction")
    plt.savefig(assets_dir / "confusion_matrix.png", bbox_inches="tight")
    plt.close()

    fpr, tpr, _ = roc_curve(y_true, val_loss)
    roc_auc = float(auc(fpr, tpr))
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (area = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC (Receiver Operating Characteristic)")
    plt.legend(loc="lower right")
    plt.savefig(assets_dir / "roc_curve.png", bbox_inches="tight")
    plt.close()

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, pos_label=1, average="binary", zero_division=0
    )
    return {
        "roc_auc": round(roc_auc, 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
    }


def train(
    data_path: Path,
    epochs: int = 10,
    batch_size: int = 128,
    lr: float = 1e-3,
    output_dir: Path = MODELS_DIR,
    assets_dir: Path = ASSETS_DIR,
    seed: int = 42,
) -> dict:
    """Train the autoencoder on normal transactions and persist model artifacts."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{data_path}'. See data/README.md for download instructions."
        )

    logger.info("Loading dataset from %s", data_path)
    df = add_hour_feature(pd.read_csv(data_path))
    train_df, val_df = split_train_val(df, train_frac=0.90, random_state=seed)

    X_train = build_feature_matrix(train_df, FEATURES)
    X_val = build_feature_matrix(val_df, FEATURES)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training on device=%s with %d normal samples", device, len(X_train_scaled))

    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
    train_loader = DataLoader(
        TensorDataset(X_train_tensor, X_train_tensor),
        batch_size=batch_size,
        shuffle=True,
    )

    model = Autoencoder(input_dim=len(FEATURES)).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    epoch_losses: list[float] = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch_x, _ in train_loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_x)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        avg_loss = total_loss / len(train_loader)
        epoch_losses.append(avg_loss)
        logger.info("Epoch [%d/%d] - Loss: %.6f", epoch + 1, epochs, avg_loss)

    model.eval()
    with torch.no_grad():
        train_recon = model(X_train_tensor.to(device))
        train_mse = torch.mean((train_recon - X_train_tensor.to(device)) ** 2, dim=1).cpu().numpy()
        threshold = float(np.mean(train_mse) + 3.0 * np.std(train_mse))

        X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32, device=device)
        val_recon = model(X_val_tensor)
        val_mse = torch.mean((val_recon - X_val_tensor) ** 2, dim=1).cpu().numpy()

    metrics = save_plots(assets_dir, epoch_losses, val_mse, val_df["Class"].to_numpy(), threshold)

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_dir / "autoencoder.pt")
    with (output_dir / "scaler.pkl").open("wb") as fp:
        pickle.dump(scaler, fp)

    metadata = {
        "architecture": "Autoencoder(30 -> 64 -> 32 -> 16 -> 32 -> 64 -> 30)",
        "features": FEATURES,
        "threshold": round(threshold, 6),
        "threshold_rule": "mean(train_mse) + 3 * std(train_mse)",
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "final_train_loss": round(epoch_losses[-1], 6),
        "validation_metrics": metrics,
    }
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as fp:
        json.dump(metadata, fp, indent=2)

    logger.info(
        "Saved artifacts to %s (threshold=%.6f, roc_auc=%.4f)",
        output_dir,
        threshold,
        metrics["roc_auc"],
    )
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Credit Card Fraud Autoencoder")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/creditcard.csv"),
        help="Path to creditcard.csv",
    )
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate")
    parser.add_argument("--output-dir", type=Path, default=MODELS_DIR, help="Artifact output directory")
    parser.add_argument("--assets-dir", type=Path, default=ASSETS_DIR, help="Plot output directory")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for training the fraud detection autoencoder."""
    args = parse_args()
    train(
        data_path=args.data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        output_dir=args.output_dir,
        assets_dir=args.assets_dir,
    )


if __name__ == "__main__":
    main()
