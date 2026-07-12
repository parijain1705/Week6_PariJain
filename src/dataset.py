"""
dataset.py
----------
Task 1 (Load and preprocess MNIST) and Task 2 (Add artificial noise) live here.

- Loads MNIST via torchvision (data already cached locally under ./data/MNIST).
- Normalizes pixel values to [0, 1].
- Splits the 60,000 training images into a 48,000 / 12,000 train/validation split,
  keeping the official 10,000 image test set untouched for final evaluation.
- Wraps everything in a NoisyMNIST Dataset that returns (noisy_image, clean_image) pairs,
  generating fresh Gaussian noise every time an item is requested (acts as on-the-fly
  data augmentation across epochs).
"""

import torch
from torch.utils.data import Dataset, random_split
from torchvision import datasets, transforms

DATA_ROOT = "./data"


def add_gaussian_noise(images: torch.Tensor, noise_factor: float = 0.4) -> torch.Tensor:
    """Add Gaussian noise to a batch/single tensor of images in [0, 1] and re-clip.

    Args:
        images: tensor of pixel values in [0, 1], any shape.
        noise_factor: standard deviation multiplier for the noise. Higher = noisier.
    Returns:
        Noisy tensor, clipped back to a valid [0, 1] pixel range.
    """
    noise = torch.randn_like(images) * noise_factor
    noisy = images + noise
    return torch.clamp(noisy, 0.0, 1.0)


class NoisyMNIST(Dataset):
    """Wraps a clean MNIST split and returns (noisy_input, clean_target) pairs."""

    def __init__(self, base_dataset, noise_factor: float = 0.4):
        self.base_dataset = base_dataset
        self.noise_factor = noise_factor

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        clean_img, _label = self.base_dataset[idx]  # discard digit label, unsupervised task
        noisy_img = add_gaussian_noise(clean_img, self.noise_factor)
        return noisy_img, clean_img


def get_datasets(noise_factor: float = 0.4, val_size: int = 12000, seed: int = 42):
    """Load MNIST, preprocess, split, and wrap with noise.

    Returns:
        train_ds, val_ds, test_ds (all NoisyMNIST instances)
    """
    transform = transforms.ToTensor()  # scales uint8 [0,255] -> float32 [0,1], shape (1,28,28)

    full_train = datasets.MNIST(root=DATA_ROOT, train=True, download=True, transform=transform)
    test_clean = datasets.MNIST(root=DATA_ROOT, train=False, download=True, transform=transform)

    train_size = len(full_train) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_clean, val_clean = random_split(full_train, [train_size, val_size], generator=generator)

    train_ds = NoisyMNIST(train_clean, noise_factor)
    val_ds = NoisyMNIST(val_clean, noise_factor)
    test_ds = NoisyMNIST(test_clean, noise_factor)

    return train_ds, val_ds, test_ds


if __name__ == "__main__":
    train_ds, val_ds, test_ds = get_datasets()
    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}  Test: {len(test_ds)}")
    noisy, clean = train_ds[0]
    print("Noisy shape:", noisy.shape, "range:", noisy.min().item(), noisy.max().item())
    print("Clean shape:", clean.shape, "range:", clean.min().item(), clean.max().item())
