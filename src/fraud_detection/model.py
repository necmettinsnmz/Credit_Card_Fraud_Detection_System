"""PyTorch Autoencoder architecture for unsupervised anomaly detection."""

from __future__ import annotations

import torch
import torch.nn as nn


class Autoencoder(nn.Module):
    """Symmetric MLP autoencoder that learns to reconstruct normal transactions."""

    def __init__(self, input_dim: int = 30) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
        )
        self.decoder = nn.Sequential(
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Project input tensor into the 16-dimensional latent bottleneck."""
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct input features through the encoder-decoder bottleneck."""
        return self.decoder(self.encoder(x))
