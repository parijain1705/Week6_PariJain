"""
evaluate.py
-----------
Task 4: Generate denoised outputs on the test set and quantify performance.
Task 5: Result visualization (original vs noisy vs reconstructed).
Innovation (optional): evaluate the trained model across several unseen noise
levels to study robustness, using MSE, PSNR, and SSIM as evaluation metrics.
"""

import json

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.dataset import DATA_ROOT, add_gaussian_noise
from src.model import ConvDenoisingAutoencoder
from src.utils import batch_psnr, batch_ssim, plot_comparison_grid, plot_noise_level_grid

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(checkpoint_path="models/denoising_autoencoder.pth"):
    model = ConvDenoisingAutoencoder().to(DEVICE)
    ckpt = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    trained_noise_factor = ckpt.get("noise_factor", 0.4)
    print(f"Loaded checkpoint from epoch {ckpt['epoch']} (val_loss={ckpt['val_loss']:.5f}, "
          f"trained at noise_factor={trained_noise_factor})")
    return model, trained_noise_factor


@torch.no_grad()
def evaluate_at_noise_level(model, test_clean_ds, noise_factor, batch_size=256):
    """Evaluate the (already-trained) model at a given noise level on the full test set."""
    loader = DataLoader(test_clean_ds, batch_size=batch_size, shuffle=False, num_workers=0)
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
        "noise_factor": noise_factor,
        "mse": total_mse / n_batches,
        "psnr_db": total_psnr / n_batches,
        "ssim": total_ssim / n_batches,
    }


def main():
    model, trained_noise_factor = load_model()

    transform = transforms.ToTensor()
    test_clean_ds = datasets.MNIST(root=DATA_ROOT, train=False, download=True, transform=transform)

    # ---- Task 4: metrics at the noise level the model was trained on ----
    print("\nEvaluating on test set at training noise level...")
    primary_metrics = evaluate_at_noise_level(model, test_clean_ds, trained_noise_factor)
    print(f"  MSE={primary_metrics['mse']:.5f}  PSNR={primary_metrics['psnr_db']:.2f} dB  "
          f"SSIM={primary_metrics['ssim']:.4f}")

    # Compare against the noisy-input-vs-clean baseline (i.e. "doing nothing")
    print("Evaluating the no-denoising baseline (noisy input vs clean target)...")
    loader = DataLoader(test_clean_ds, batch_size=256, shuffle=False, num_workers=0)
    mse_fn = torch.nn.MSELoss()
    base_mse, base_psnr, base_ssim, nb = 0.0, 0.0, 0.0, 0
    with torch.no_grad():
        for clean, _ in loader:
            clean = clean.to(DEVICE)
            noisy = add_gaussian_noise(clean, trained_noise_factor)
            base_mse += mse_fn(noisy, clean).item()
            base_psnr += batch_psnr(clean, noisy)
            base_ssim += batch_ssim(clean, noisy)
            nb += 1
    baseline_metrics = {"mse": base_mse / nb, "psnr_db": base_psnr / nb, "ssim": base_ssim / nb}
    print(f"  MSE={baseline_metrics['mse']:.5f}  PSNR={baseline_metrics['psnr_db']:.2f} dB  "
          f"SSIM={baseline_metrics['ssim']:.4f}")

    # ---- Innovation: robustness across noise levels not necessarily seen in training ----
    print("\nEvaluating robustness across a range of noise levels...")
    noise_levels = [0.2, 0.4, 0.6, 0.8]
    sweep_results = [evaluate_at_noise_level(model, test_clean_ds, nf) for nf in noise_levels]
    for r in sweep_results:
        print(f"  noise={r['noise_factor']:.1f} -> MSE={r['mse']:.5f}  PSNR={r['psnr_db']:.2f} dB  "
              f"SSIM={r['ssim']:.4f}")

    # ---- Task 5: visualization ----
    print("\nGenerating visualizations...")
    sample_clean = torch.stack([test_clean_ds[i][0] for i in range(8)]).to(DEVICE)
    sample_noisy = add_gaussian_noise(sample_clean, trained_noise_factor)
    with torch.no_grad():
        sample_recon = model(sample_noisy)
    plot_comparison_grid(
        sample_clean, sample_noisy, sample_recon,
        save_path="results/figures/comparison_grid.png",
        n=8,
        title=f"Original vs Noisy (\u03c3={trained_noise_factor}) vs Denoised",
    )

    # One digit across all noise levels, for the robustness figure
    digit_clean = test_clean_ds[3][0].unsqueeze(0).to(DEVICE)  # index 3 is a '1' in MNIST test set
    noisy_by_level, recon_by_level = {}, {}
    with torch.no_grad():
        for nf in noise_levels:
            noisy = add_gaussian_noise(digit_clean, nf)
            recon = model(noisy)
            noisy_by_level[nf] = noisy[0]
            recon_by_level[nf] = recon[0]
    plot_noise_level_grid(
        digit_clean[0], noisy_by_level, recon_by_level,
        save_path="results/figures/noise_level_sweep.png",
    )

    # ---- Save all metrics ----
    all_metrics = {
        "primary_noise_factor": trained_noise_factor,
        "denoised_metrics": primary_metrics,
        "no_denoising_baseline_metrics": baseline_metrics,
        "noise_level_sweep": sweep_results,
    }
    with open("results/metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)
    print("\nSaved metrics.json and figures to results/")


if __name__ == "__main__":
    main()
