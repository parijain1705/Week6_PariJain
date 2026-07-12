"""
train.py
--------
Task 3: Build and train the Denoising Autoencoder.

Pipeline:
  - Loads noisy/clean MNIST train + validation sets (src/dataset.py)
  - Trains src.model.ConvDenoisingAutoencoder with MSELoss + Adam
  - Tracks train/validation loss per epoch, saves a "latest" checkpoint every
    epoch (for resuming interrupted runs) and a separate "best" checkpoint
    whenever validation loss improves (used for evaluation).
  - Appends to a CSV training log after every epoch (crash/interrupt safe)
    and regenerates the loss-curve plot at the end of each run.
"""

import csv
import os
import time

import torch
from torch.utils.data import DataLoader

from src.dataset import get_datasets
from src.model import ConvDenoisingAutoencoder, count_parameters
from src.utils import plot_loss_curve

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train(
    noise_factor: float = 0.4,
    epochs: int = 12,
    batch_size: int = 256,
    lr: float = 1e-3,
    model_out: str = "models/denoising_autoencoder.pth",
    latest_out: str = "models/denoising_autoencoder_latest.pth",
    log_out: str = "results/training_log.csv",
    plot_out: str = "results/figures/loss_curve.png",
    seed: int = 42,
    resume: bool = False,
    max_epochs_this_run: int = None,
):
    """Train (or resume training) the denoising autoencoder.

    resume=True picks up from `latest_out` (if present), so training can be
    split across multiple shorter runs. `model_out` always holds the best
    (lowest validation loss) checkpoint seen so far; `latest_out` always holds
    the most recent epoch's weights, used purely to resume.
    max_epochs_this_run caps how many epochs to run in *this* call.
    """
    torch.manual_seed(seed)

    print(f"Device: {DEVICE}")
    train_ds, val_ds, _test_ds = get_datasets(noise_factor=noise_factor, seed=seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = ConvDenoisingAutoencoder().to(DEVICE)
    print(f"Model parameters: {count_parameters(model):,}")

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
        print(f"Resumed from latest checkpoint after epoch {ckpt['epoch']} "
              f"(best_val_loss_so_far={best_val_loss:.5f})")

    if not os.path.exists(log_out):
        with open(log_out, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_mse", "val_mse"])

    end_epoch = epochs if max_epochs_this_run is None else min(epochs, start_epoch - 1 + max_epochs_this_run)

    for epoch in range(start_epoch, end_epoch + 1):
        t0 = time.time()

        # ---- Train ----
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

        # ---- Validate ----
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
        print(f"Epoch {epoch:2d}/{epochs} | train_mse={train_loss:.5f} | val_mse={val_loss:.5f} | {elapsed:.1f}s",
              flush=True)

        # Append to CSV immediately (crash-safe)
        with open(log_out, "a", newline="") as f:
            csv.writer(f).writerow([epoch, train_loss, val_loss])

        # Always save "latest" so we can resume
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "val_loss": val_loss,
                "noise_factor": noise_factor,
            },
            latest_out,
        )

        # Save "best" only on improvement
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "noise_factor": noise_factor,
                },
                model_out,
            )

    # Regenerate the loss curve from the full CSV history
    all_train, all_val = [], []
    with open(log_out) as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            all_train.append(float(row[1]))
            all_val.append(float(row[2]))
    plot_loss_curve(all_train, all_val, plot_out)

    print(f"\nBest validation MSE so far: {best_val_loss:.5f}")
    print(f"Best model checkpoint: {model_out}")
    print(f"Latest (resume) checkpoint: {latest_out}")
    print(f"Training log: {log_out}")
    print(f"Loss curve: {plot_out}")
    if end_epoch < epochs:
        print(f"\n{epochs - end_epoch} epoch(s) remaining -> re-run with resume=True to continue.")
    else:
        print("\nTraining complete: reached target epoch count.")

    return model, all_train, all_val


if __name__ == "__main__":
    train()
