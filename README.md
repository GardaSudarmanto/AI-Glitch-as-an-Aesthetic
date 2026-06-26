# ⚡ AdaIN — Real-Time Arbitrary Neural Style Transfer

**PyTorch implementation of Adaptive Instance Normalization**
*Huang & Belongie, ICCV 2017 — "Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization"*

This notebook implements AdaIN as a **modern, feed-forward baseline** for comparison against optimization-based Neural Style Transfer, specifically:

> *Image Style Transfer Based on VGG Neural Network Model* — Tao, IEEE AEECA 2022

> **Theme:** *AI Glitch as Aesthetic — Transferring Generative Artifact Signatures*

---

## 📊 AdaIN vs. Paper Tao 2022 (VGG-NST)

| Aspect | Paper Tao 2022 (VGG-NST) | **AdaIN (this notebook)** |
|---|---|---|
| Paradigm | Optimization-based (2500 iterations) | Feed-forward (single forward pass) |
| New style | Re-run 2500 iterations | Instant, no retraining |
| Speed | ~2–10 minutes | ~50–200 ms |
| Style strength control (α) | None | ✓ Real-time, continuous |
| Style loss cost @ C=512 | O(C²) — Gram matrix | O(C) — feature statistics |

---

## 🧩 How It Works

AdaIN aligns the channel-wise mean and standard deviation of the content feature map to those of the style feature map:

```
AdaIN(x, y) = σ(y) · ( (x − μ(x)) / σ(x) ) + μ(y)
```

where `x` = content features, `y` = style features, extracted from a frozen VGG-19 encoder. A trainable decoder (mirroring VGG-19) then inverts the normalized features back into an image. A scalar `α ∈ [0, 1]` interpolates between content (`α=0`) and fully stylized output (`α=1`).

### Architecture

```
Content image ──┐
                ├──► VGG-19 Encoder (frozen, up to relu4_1) ──► AdaIN ──► Decoder (mirror VGG-19) ──► Stylized output
Style image ────┘
```

- **Encoder:** VGG-19 (ImageNet pretrained), truncated at `relu4_1`, frozen.
- **AdaIN layer:** O(C) channel-wise statistic alignment (mean + std).
- **Decoder:** Mirrors the encoder (512→256→128→64→3) using reflection-padded convs + nearest-neighbor upsampling.

---

## 🗂️ Notebook Structure

| Section | Contents |
|---|---|
| **[A]** Setup | Install dependencies, imports, device detection |
| **[B]** Core Modules | Image utilities, AdaIN layer, VGG-19 encoder, decoder |
| **[C]** Model & Loss | Full `AdaINModel`, content + style loss functions |
| **[D]** Training | Dataset class + training loop (optional — pretrained weights are used by default) |
| **[E]** Inference | Download/load pretrained decoder weights, run style transfer |
| **[F]** Visualization | Internal pipeline visualization, feature statistics, alpha sweep, style interpolation |
| **[G]** Evaluation | SSIM, PSNR, feature distance, Gram distance, speed benchmark vs. Tao 2022 |

> Section **[D]** only defines the training loop — for inference with pretrained weights, jump straight to **[E]**.

---

## ✨ Features

- **Real-time inference** (~50–200 ms per image pair on GPU)
- **Continuous style strength control** via the `alpha` parameter
- **Multi-style interpolation** — blend two style images together
- **Step-by-step pipeline visualization** — see encoded features, AdaIN-transformed features, and decoder output at every stage
- **Per-channel feature statistics** comparison (before vs. after AdaIN)
- **Quantitative evaluation suite:**
  - SSIM & PSNR (vs. content and style)
  - Content feature distance (relu4_1)
  - Style Gram-matrix distance
  - Inference speed benchmark vs. the Tao 2022 baseline
- **Automatic fallback images** — if image URLs fail to download, synthetic content/style images are generated so the notebook still runs end-to-end

---

## 🚀 Getting Started

### Requirements

- Python 3.x
- PyTorch + torchvision
- `scikit-image`, `requests`, `numpy`, `matplotlib`, `Pillow`
- GPU recommended (notebook is configured for a Colab T4 runtime, but runs on CPU too)

### Run on Google Colab

This notebook is designed to run out-of-the-box on Google Colab (GPU runtime recommended):

1. Open the notebook in Colab.
2. Run sections **[A]** → **[B]** → **[C]** to set up the model.
3. Skip **[D]** (training) unless you want to train the decoder yourself.
4. Run **[E]** to download pretrained decoder weights (~6 MB) and perform inference.
5. Run **[F]** and **[G]** for visualizations and evaluation metrics.

### Run locally

```bash
pip install torch torchvision scikit-image requests matplotlib pillow
jupyter notebook adain_fixed_final.ipynb
```

### Pretrained Weights

The decoder weights (~6 MB) are sourced from the [`naoto0804/pytorch-AdaIN`](https://github.com/naoto0804/pytorch-AdaIN) implementation. Section **[E.1]** handles downloading and validating the weight file automatically, with an integrity check (expected size 4–20 MB) to catch corrupted/incorrect downloads.

---

## 📈 Evaluation

Section **[G]** computes, for multiple values of `α`:

- SSIM and PSNR against both content and style images
- Content feature distance (deep feature similarity)
- Style Gram-matrix distance
- Inference time (ms), benchmarked against an estimated ~5-minute runtime for the optimization-based Tao 2022 method

Output images and visualization plots (feature maps, decoder architecture, loss complexity comparison, alpha sweep, evaluation charts) are saved as `.png` files at the end of the notebook.

---

## 📚 References

1. Huang, X., & Belongie, S. (2017). *Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization.* ICCV 2017.
2. Tao, et al. (2022). *Image Style Transfer Based on VGG Neural Network Model.* IEEE AEECA 2022.
3. Pretrained decoder weights: [naoto0804/pytorch-AdaIN](https://github.com/naoto0804/pytorch-AdaIN)

---

## 📝 Notes

- In-notebook print statements and comments are written in Bahasa Indonesia.
- Default content/style images are loaded from Wikimedia Commons URLs (with automatic synthetic-image fallback if downloads fail).

---

## 📄 License

Add your license of choice here (e.g. MIT).
