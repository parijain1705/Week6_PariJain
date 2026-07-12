# Denoising Autoencoder on MNIST

A convolutional Denoising Autoencoder trained to remove Gaussian noise from handwritten digit
images, built with PyTorch on the [MNIST dataset](https://www.kaggle.com/datasets/awsaf49/mnist-dataset).
Architecture direction inspired by [parijain1705/MNIST-Autoecncoder](https://github.com/parijain1705/MNIST-Autoecncoder).

**➡️ Start here:** [`notebooks/Denoising_Autoencoder_MNIST.ipynb`](notebooks/Denoising_Autoencoder_MNIST.ipynb) —
a fully-worked, already-executed notebook covering every step below with explanations, code, and
real output figures.

## Task checklist

| # | Task | Where |
|---|---|---|
| 1 | Load and preprocess MNIST | `src/dataset.py` |
| 2 | Add artificial noise | `src/dataset.py` (`add_gaussian_noise`) |
| 3 | Build & train the Denoising Autoencoder | `src/model.py`, `src/train.py` |
| 4 | Generate denoised outputs on the test set | `src/evaluate.py` |
| 5 | Results, code, and observations | `results/`, this README, the notebook |

## Results at a glance

Trained at `noise_factor=0.4`, evaluated on the full 10,000-image MNIST test set:

| Model | Params | Test MSE ↓ | Test PSNR (dB) ↑ | Test SSIM ↑ |
|---|---:|---:|---:|---:|
| No denoising (noisy input vs. clean target) | – | 0.0796 | 11.00 | 0.447 |
| FFNN autoencoder (baseline) | 435,536 | 0.0177 | 17.97 | 0.770 |
| **Conv autoencoder (primary model)** | **37,825** | **0.0077** | **21.43** | **0.887** |

The conv model cuts MSE by **~10×** relative to doing nothing, and beats the much larger
fully-connected baseline (11.5× fewer parameters) on every metric.

**Robustness across noise levels** (model trained only at `noise_factor=0.4`, evaluated at others):

| Noise factor (σ) | MSE | PSNR (dB) | SSIM |
|---|---:|---:|---:|
| 0.2 (mild) | 0.0039 | 24.50 | 0.945 |
| 0.4 (training level) | 0.0078 | 21.40 | 0.887 |
| 0.6 | 0.0205 | 17.10 | 0.660 |
| 0.8 (severe) | 0.0452 | 13.57 | 0.488 |

Performance degrades gracefully rather than catastrophically as noise increases — evidence the
model learned general digit structure rather than memorizing the training noise distribution.

See `results/figures/` for the loss curve, original/noisy/denoised comparison grid, the
noise-level robustness sweep, and the FFNN-vs-Conv comparison figure.

## Architecture

**`ConvDenoisingAutoencoder`** (primary model, `src/model.py`)
- Encoder: `Conv2d(stride=2) → BN → ReLU` × 2, `28×28×1 → 14×14×32 → 7×7×64`
- Decoder: `Upsample(nearest) → Conv2d → BN → ReLU` × 2, `7×7×64 → 14×14×32 → 28×28×1`, final `Sigmoid`
- Nearest-neighbour upsampling + regular convolution is used instead of transposed convolution to
  avoid checkerboard artifacts.

**`FFNNDenoisingAutoencoder`** (baseline for comparison)
- `784 → 256 → 64 → 256 → 784` fully-connected encoder/decoder.

**Training setup:** MSE loss, Adam (`lr=1e-3`), batch size 256, 12 epochs (conv model) / 8 epochs
(FFNN baseline), 48,000/12,000 train/validation split from the 60,000 training images, official
10,000-image test set held out for final evaluation.

## Key observations / analysis

- A lightweight conv autoencoder (~38k params) removes the large majority of additive Gaussian
  noise while preserving digit topology (loops, crossings, stroke endpoints).
- Reconstructions are mildly blurrier than ground truth — a known consequence of pixel-wise MSE
  loss, which encourages averaging over plausible outputs at ambiguous edges. A perceptual/
  adversarial loss (as in VAEs/GANs) would likely sharpen results further.
- Convolutional inductive bias matters: with 11.5× fewer parameters, the conv model clearly beats
  the FFNN baseline, since conv layers exploit spatial locality that a flattened vector discards.
- The model generalizes well beyond its training noise level, though very severe noise (σ=0.8)
  genuinely destroys stroke information no denoiser could fully recover.

**Challenges:** training ran on a single CPU core (no GPU available), so the primary model was
kept small and epochs limited to 12 — sufficient for the validation loss to clearly converge (see
`results/figures/loss_curve.png`). An early version used `ConvTranspose2d` in the decoder, which
produced visible checkerboard artifacts; switching to upsample+conv fixed this. The Kaggle dataset
linked in the task required authentication unavailable in this environment, so the identical
underlying MNIST IDX data was sourced directly — a 1:1 equivalent to the Kaggle CSV/PNG mirror.

## Project structure

```
.
├── data/MNIST/raw/            # MNIST IDX files (cached locally)
├── models/                    # Trained checkpoints (.pth)
├── notebooks/
│   └── Denoising_Autoencoder_MNIST.ipynb   # main deliverable — start here
├── results/
│   ├── figures/                # loss curve, comparison grids, noise sweep, model comparison
│   ├── metrics.json             # conv model test metrics + noise-level sweep
│   ├── baseline_comparison.json # conv vs FFNN vs no-denoising comparison table
│   ├── training_log.csv         # per-epoch train/val loss (conv model)
│   └── ffnn_training_log.csv    # per-epoch train/val loss (FFNN baseline)
├── src/
│   ├── dataset.py    # Task 1 + 2: load, preprocess, noise
│   ├── model.py       # Task 3: architectures
│   ├── train.py        # Task 3: training loop (crash-safe / resumable)
│   ├── evaluate.py      # Task 4 + 5: test metrics + visualizations
│   ├── baseline_ffnn.py  # Innovation: FFNN baseline for comparison
│   └── utils.py            # PSNR/SSIM metrics + plotting helpers
├── requirements.txt
└── README.md
```

## Reproducing

```bash
pip install -r requirements.txt

# Train the primary convolutional model (12 epochs)
python -m src.train

# Train the FFNN baseline (8 epochs)
python -m src.baseline_ffnn

# Evaluate on the test set + generate all figures
python -m src.evaluate
```

`src/train.py` and `src/baseline_ffnn.py` support resuming (`train(resume=True)`), useful on
slower hardware — every epoch is checkpointed and logged immediately, so an interrupted run can
pick up exactly where it left off.
