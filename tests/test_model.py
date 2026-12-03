import torch

from fraud_detection.model import Autoencoder


def test_autoencoder_forward_and_encode_shapes():
    model = Autoencoder(input_dim=30)
    batch = torch.randn(4, 30)

    latent = model.encode(batch)
    reconstructed = model(batch)

    assert latent.shape == (4, 16)
    assert reconstructed.shape == (4, 30)
