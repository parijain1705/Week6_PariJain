"""
model.py
--------
Task 3: Encoder / decoder architecture for the Denoising Autoencoder.

Two architectures are provided:

1. ConvDenoisingAutoencoder (primary model)
   A convolutional encoder-decoder. The encoder downsamples 28x28x1 -> 7x7x64
   (a ~4x compression of pixel count) using strided convolutions. The decoder
   uses nearest-neighbour upsampling followed by regular convolutions (instead
   of transposed convolutions) to avoid the checkerboard-artifact problem that
   transposed convolutions are known to introduce.

2. FFNNDenoisingAutoencoder (baseline for comparison, see "Innovation" section
   in the notebook / README)
   A simple fully-connected encoder-decoder operating on flattened 784-d vectors.
"""

import torch
import torch.nn as nn


class ConvDenoisingAutoencoder(nn.Module):
    """Convolutional denoising autoencoder with upsample+conv decoder."""

    def __init__(self, latent_channels: int = 64):
        super().__init__()

        # Encoder: 28x28x1 -> 14x14x32 -> 7x7x64
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),   # 28 -> 14
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, latent_channels, kernel_size=3, stride=2, padding=1),  # 14 -> 7
            nn.BatchNorm2d(latent_channels),
            nn.ReLU(inplace=True),
        )

        # Decoder: 7x7x64 -> 14x14x32 -> 28x28x1, via upsample + conv (no checkerboarding)
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),            # 7 -> 14
            nn.Conv2d(latent_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"),            # 14 -> 28
            nn.Conv2d(32, 1, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),  # pixels normalized to [0, 1]
        )

    def forward(self, x):
        latent = self.encoder(x)
        out = self.decoder(latent)
        return out

    def encode(self, x):
        return self.encoder(x)


class FFNNDenoisingAutoencoder(nn.Module):
    """Simple fully-connected denoising autoencoder, used as a baseline comparison."""

    def __init__(self, input_dim: int = 784, latent_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, latent_dim),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, input_dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        shape = x.shape
        flat = x.view(x.size(0), -1)
        latent = self.encoder(flat)
        out = self.decoder(latent)
        return out.view(shape)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    x = torch.randn(8, 1, 28, 28).clamp(0, 1)

    conv_model = ConvDenoisingAutoencoder()
    out = conv_model(x)
    print("ConvDenoisingAutoencoder output shape:", out.shape)
    print("ConvDenoisingAutoencoder params:", count_parameters(conv_model))

    ffnn_model = FFNNDenoisingAutoencoder()
    out2 = ffnn_model(x)
    print("FFNNDenoisingAutoencoder output shape:", out2.shape)
    print("FFNNDenoisingAutoencoder params:", count_parameters(ffnn_model))
