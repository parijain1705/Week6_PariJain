"""
utils.py
--------
Evaluation metrics (PSNR, SSIM, MSE) and visualization helpers used across
training, evaluation, and the notebook. Supports Task 4 (denoising performance),
Task 5 (result visualization), and the "Innovation" grading criterion
(additional evaluation metrics beyond plain MSE).
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as sk_psnr
from skimage.metrics import structural_similarity as sk_ssim


@torch.no_grad()
def batch_psnr(clean: torch.Tensor, recon: torch.Tensor) -> float:
    """Average PSNR (dB) over a batch of images in [0, 1], shape (N, 1, H, W)."""
    clean_np = clean.cpu().numpy()
    recon_np = recon.cpu().numpy()
    scores = [sk_psnr(clean_np[i, 0], recon_np[i, 0], data_range=1.0) for i in range(clean_np.shape[0])]
    return float(np.mean(scores))


@torch.no_grad()
def batch_ssim(clean: torch.Tensor, recon: torch.Tensor) -> float:
    """Average SSIM over a batch of images in [0, 1], shape (N, 1, H, W)."""
    clean_np = clean.cpu().numpy()
    recon_np = recon.cpu().numpy()
    scores = [sk_ssim(clean_np[i, 0], recon_np[i, 0], data_range=1.0) for i in range(clean_np.shape[0])]
    return float(np.mean(scores))


def plot_loss_curve(train_losses, val_losses, save_path):
    plt.figure(figsize=(7, 4.5))
    epochs = range(1, len(train_losses) + 1)
    plt.plot(epochs, train_losses, marker="o", label="Train loss (MSE)")
    plt.plot(epochs, val_losses, marker="o", label="Validation loss (MSE)")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Denoising Autoencoder Training Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_comparison_grid(clean, noisy, recon, save_path, n=8, title=None):
    """Plot 3 rows (original / noisy / reconstructed) x n columns of digit examples."""
    fig, axes = plt.subplots(3, n, figsize=(1.4 * n, 4.6))
    row_labels = ["Original", "Noisy Input", "Denoised\n(Reconstructed)"]
    data_rows = [clean, noisy, recon]

    for row in range(3):
        for col in range(n):
            ax = axes[row, col]
            img = data_rows[row][col].squeeze().cpu().numpy()
            ax.imshow(img, cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(row_labels[row], fontsize=11)
    if title:
        fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_noise_level_grid(clean_img, noisy_imgs_dict, recon_imgs_dict, save_path):
    """Show one digit denoised across several noise levels: rows=noise levels, cols=[clean, noisy, recon]."""
    levels = list(noisy_imgs_dict.keys())
    fig, axes = plt.subplots(len(levels), 3, figsize=(4.2, 1.5 * len(levels)))
    for i, level in enumerate(levels):
        imgs = [clean_img, noisy_imgs_dict[level], recon_imgs_dict[level]]
        titles = ["Clean", f"Noisy (\u03c3={level})", "Denoised"]
        for j in range(3):
            ax = axes[i, j] if len(levels) > 1 else axes[j]
            ax.imshow(imgs[j].squeeze().cpu().numpy(), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(titles[j], fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
