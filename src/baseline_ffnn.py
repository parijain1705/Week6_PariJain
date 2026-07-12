"""
baseline_ffnn.py
-----------------
Innovation (optional): trains a simple fully-connected denoising autoencoder
as a baseline to compare against the convolutional model in model.py /
train.py. Produces a comparison table (params, test MSE, PSNR, SSIM) saved to
results/baseline_comparison.json, referenced in the README / notebook.
"""

import csv
import os
import time

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.dataset import DATA_ROOT, add_gaussian_noise, get_datasets
from src.model import FFNNDenoisingAutoencoder, count_parameters
from src.utils import batch_psnr, batch_ssim

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_ffnn(
    noise_factor: float = 0.4,
    epochs: int = 8,
    batch_size: int = 256,
    lr: float = 1e-3,
    model_out: str = "models/ffnn_baseline.pth",
    latest_out: str = "models/ffnn_baseline_latest.pth",
    log_out: str = "results/ffnn_training_log.csv",
    seed: int = 42,
    resume: bool = False,
    max_epochs_this_run: int = None,
):
    torch.manual_seed(seed)
    train_ds, val_ds, _test_ds = get_datasets(noise_factor=noise_factor, seed=seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = FFNNDenoisingAutoencoder().to(DEVICE)
    print(f"FFNN baseline parameters: {count_parameters(model):,}")
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    start_epoch = 1

    if resume and os.path.exists(latest_out):
        ckpt = torch.load(latest_out, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        if os.path.exists(model_out):
            best_val_loss = torch.load(model_out, map_location=DEVICE)["val_loss"]
        print(f"Resumed from epoch {ckpt['epoch']} (best_val_loss_so_far={best_val_loss:.5f})")

    if not os.path.exists(log_out):
        with open(log_out, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_mse", "val_mse"])

    end_epoch = epochs if max_epochs_this_run is None else min(epochs, start_epoch - 1 + max_epochs_this_run)

    for epoch in range(start_epoch, end_epoch + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        for noisy, clean in train_loader:
            noisy, clean = noisy.to(DEVICE), clean.to(DEVICE)
            optimizer.zero_grad()
            recon = model(noisy)
            loss = criterion(recon, clean)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * noisy.size(0)
        train_loss = running_loss / len(train_ds)

        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for noisy, clean in val_loader:
                noisy, clean = noisy.to(DEVICE), clean.to(DEVICE)
                recon = model(noisy)
                loss = criterion(recon, clean)
                running_val_loss += loss.item() * noisy.size(0)
        val_loss = running_val_loss / len(val_ds)

        elapsed = time.time() - t0
        print(f"[FFNN] Epoch {epoch:2d}/{epochs} | train_mse={train_loss:.5f} | "
              f"val_mse={val_loss:.5f} | {elapsed:.1f}s", flush=True)

        with open(log_out, "a", newline="") as f:
            csv.writer(f).writerow([epoch, train_loss, val_loss])

        torch.save(
            {"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
             "epoch": epoch, "val_loss": val_loss, "noise_factor": noise_factor},
            latest_out,
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {"model_state_dict": model.state_dict(), "epoch": epoch,
                 "val_loss": val_loss, "noise_factor": noise_factor},
                model_out,
            )

    print(f"\n[FFNN] Best validation MSE so far: {best_val_loss:.5f}")
    if end_epoch < epochs:
        print(f"[FFNN] {epochs - end_epoch} epoch(s) remaining -> re-run with resume=True.")
    else:
        print("[FFNN] Training complete.")
    return model


@torch.no_grad()
def evaluate_ffnn(model_out="models/ffnn_baseline.pth", noise_factor=0.4):
    model = FFNNDenoisingAutoencoder().to(DEVICE)
    ckpt = torch.load(model_out, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    transform = transforms.ToTensor()
    test_clean_ds = datasets.MNIST(root=DATA_ROOT, train=False, download=True, transform=transform)
    loader = DataLoader(test_clean_ds, batch_size=256, shuffle=False, num_workers=0)
    mse_fn = torch.nn.MSELoss()

    total_mse, total_psnr, total_ssim, n_batches = 0.0, 0.0, 0.0, 0
    for clean, _label in loader:
        clean = clean.to(DEVICE)
        noisy = add_gaussian_noise(clean, noise_factor)
        recon = model(noisy)
        total_mse += mse_fn(recon, clean).item()
        total_psnr += batch_psnr(clean, recon)
        total_ssim += batch_ssim(clean, recon)
        n_batches += 1

    return {
        "mse": total_mse / n_batches,
        "psnr_db": total_psnr / n_batches,
        "ssim": total_ssim / n_batches,
        "params": count_parameters(model),
    }


if __name__ == "__main__":
    train_ffnn()
