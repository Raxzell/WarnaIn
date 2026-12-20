# WarnaIn

Monochrome image colorization and model benchmarking studio in **CIE $L^*a^*b^*$** color space using **PyTorch** and **Streamlit**.

WarnaIn evaluates three distinct Deep Learning paradigms on identical luminance inputs (`(B, 1, 224, 224)` normalized to `[-1, 1]`) to predict chrominance channels (`(B, 2, 224, 224)` in `[-1, 1]`):

1. **CNN (`ResNetUNetColorizer`)**: Pre-trained ResNet-18 encoder (1-channel $L^*$ stem) with a progressive transposed-convolution U-Net decoder (Smooth L1 + MSE regression).
2. **GAN (`Pix2PixColorizer`)**: Conditional GAN pairing a U-Net generator with a 70×70 PatchGAN discriminator operating on `[L*, a*b*]`.
3. **Transformer (`TransformerColorizer`)**: Pure-PyTorch Swin-UNet architecture using Windowed and Shifted-Window Multi-Head Self-Attention (`W-MSA` / `SW-MSA`).

---

## Features

- **Unmodified Luminance Separation**: Keeps the full-resolution source $L^*$ channel unmodified while predicting $a^*b^*$ at `224×224` and bicubically upsampling chroma to source dimensions.
- **Head-to-Head Model Comparison**: Side-by-side 4-column view comparing Input Grayscale ($L^*$), ResNet-18 U-Net, Pix2Pix GAN, and Swin-UNet with live single-image **PSNR**, **SSIM**, **MAE ($a^*b^*$)**, and host **Latency (ms)** metrics.
- **Interactive Broadsheet Studio**: Before-after comparison slider, live **Plate I–VI** archival gallery generated with the active trained checkpoint, optional post-prediction controls (`Chroma Vibrancy` default `1.00`, temperature, CLAHE, 6 semantic category priors), saturation degradation lab, and CIE $L^*a^*b^*$ channel + 2D gamut inspector.
- **Reproducible Training & Evaluation**: Standalone GPU training/evaluation pipeline in `training_kit/` (`Tesla T4`, strict raw-output evaluation on 500 COCO test images) alongside logged runs in `results/fast_2000/` and `results/full_4000/`.

> **Model Provenance Note:** Prior to completing paradigm-specific training (and retained only as a missing-checkpoint fallback in `src/model.py`), the application temporarily used the pretrained **SIGGRAPH17** prior (*Zhang et al., 2017*). All trained checkpoints in `checkpoints/` (`resnet_unet_best.pth`, `pix2pix_best.pth`, `transformer_best.pth`) and all benchmark numbers below come from models trained from scratch in `training_kit/` (using an ImageNet-initialized ResNet-18 encoder for `resnet_unet`) and evaluated strictly on **raw uncalibrated outputs** (`apply_category_chroma_prior` and UI sliders excluded).

---

## Repository Structure

```text
WarnaIn/
├── app/
│   ├── __init__.py
│   ├── app.py                           # Streamlit broadsheet UI (Studio, 3-Model Lab, CIE Lab Inspector)
│   └── components.py                    # Slider, metric cards, archival gallery, and CIE Lab plots
├── src/
│   ├── __init__.py
│   ├── model.py                         # ResNetUNet, Pix2Pix, Swin-UNet, and build_colorizer() factory
│   ├── dataset.py                       # CIE L*a*b* [-1, 1] PyTorch Dataset
│   ├── train.py                         # Multi-paradigm CLI training script
│   ├── evaluate.py                      # COCO 2017 benchmark script
│   └── utils.py                         # Color transforms, category priors, metrics
├── training_kit/                        # Self-contained Colab/T4 training & strict evaluation bundle
│   ├── data/prepare_data.py             # Deterministic train/val/test zip packager (seed 42)
│   ├── notebook/WarnaIn_Colab_Training.ipynb
│   ├── src/                             # Standalone model.py, train.py (AMP, patience=7), evaluate.py
│   ├── requirements_training.txt
│   └── README.md                        # Colab step-by-step guide (Indonesian)
├── results/
│   ├── fast_2000/                       # 2,000 train images, 12 epochs (logs, CSVs, curves, 6-sample grid)
│   └── full_4000/                       # 4,000 train images, <=25 epochs (logs, CSVs, curves, 6-sample grid)
├── checkpoints/
│   ├── resnet_unet_best.pth             # Full-run ResNet-18 U-Net best val MAE_ab checkpoint (Epoch 13)
│   ├── pix2pix_best.pth                 # Full-run Pix2Pix Generator best val MAE_ab checkpoint (Epoch 9)
│   ├── transformer_best.pth             # Full-run Swin-UNet best val MAE_ab checkpoint (Epoch 17)
│   └── README.md
├── notebooks/
│   └── WarnaIn_Training_Benchmark.ipynb # (legacy; superseded by training_kit/)
├── assets/sample_images/
├── .streamlit/config.toml
├── requirements.txt
├── packages.txt
└── README.md
```

---

## Quick Start

### 1. Setup Environment

```bash
git clone https://github.com/Raxzell/WarnaIn.git
cd WarnaIn

python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the Web App

```bash
streamlit run app/app.py
```

Open `http://localhost:8501` in your browser.

---

## Training & Evaluation (`training_kit/` & `results/`)

- **`training_kit/`**: Self-contained GPU training bundle used on Google Colab **NVIDIA Tesla T4** (`PyTorch 2.14.1+cu130`, `CUDA 13.0`, AMP enabled, `batch_size=16`, `seed=42`). Models are selected by **lowest validation `MAE_ab`** (rather than training loss, since PatchGAN adversarial loss is not directly comparable with Smooth L1/MSE) with early stopping `patience=7`. If `--resize 256` is used for Colab data transfer, only `train`/`val` splits are resized while the 500 `test` images stay at original resolution. Evaluation runs at `224×224` on raw outputs only (strict mode: fails if checkpoints are missing, no post-prediction calibration).
- **`results/fast_2000/` and `results/full_4000/`**: Contain `run_config.json`, per-epoch `loss_*.csv` and `loss_curve_*.png`, `benchmark_summary_new.csv`, `benchmark_summary_new.md`, `per_image_metrics.csv` (500 test images), and `comparison_6_samples.png`.

> **Dataset Availability:** `data/splits/` (`4,000` train / `500` val / `500` test images derived from COCO 2017 `val2017` and annotations, whose generation script is outside this repository) is **not included in this repository** (excluded via `.gitignore`) and must be provided locally to re-run `training_kit/` training or evaluation.

### Reproduce Training & Strict Evaluation

```bash
# Pack deterministic splits for Colab/GPU training
python training_kit/data/prepare_data.py --source_dir data/splits --out_zip training_kit/data_splits.zip --resize 256 --seed 42

# Full training run via standalone kit
python training_kit/src/train.py --engine all --data_dir data/splits --out_dir training_kit/outputs/checkpoints_new --reports_dir training_kit/outputs/reports_new --epochs 25 --batch_size 16 --amp --patience 7 --seed 42

# Strict raw-output evaluation on 500 COCO test images
python training_kit/src/evaluate.py --data_dir data/splits --ckpt_dir checkpoints --reports_dir training_kit/outputs/reports_new --img_size 224 --max_samples 500 --seed 42
```

---

## Benchmark Results (COCO 2017 Test Set — 500 Images, `224×224`, Tesla T4, Raw Output)

Official full-run results from [`results/full_4000/benchmark_summary_new.csv`](results/full_4000/benchmark_summary_new.csv) (raw model predictions without category priors or UI sliders, warmed latency on **Tesla T4**):

| Model Family | Learning Paradigm | PSNR (dB) ↑ | SSIM ↑ | MAE ($a^*b^*$) ↓ | T4 Latency (ms/frame) ↓ | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **CNN: ResNet-18 U-Net** | Pixel Regression (`Smooth L1 + MSE`) | **23.58 ± 4.11** | **0.9156 ± 0.0669** | **8.77 ± 4.51** | 9.97 ± 0.42 | Highest pixel fidelity; latency comparable to Pix2Pix (~10 ms); tends toward conservative neutral saturation on ambiguous textures. |
| **GAN: Pix2Pix cGAN** | Adversarial (`U-Net + PatchGAN 70×70`) | 21.96 ± 3.77 | 0.8897 ± 0.0794 | 10.41 ± 4.98 | 10.45 ± 0.55 | Bolder local contrast; lower PSNR/SSIM and occasional color bleeding (*perception–distortion tradeoff*). |
| **Transformer: Swin-UNet** | Windowed Self-Attention (`W-MSA / SW-MSA`) | 23.12 ± 4.26 | 0.9129 ± 0.0679 | 9.43 ± 5.06 | 21.41 ± 0.80 | Ranks second in accuracy with smooth regional tone coherence; ~2.15× slower than CNN on T4. |

### `fast_2000` vs. `full_4000` Scenario Summary (`Tesla T4`, `N = 500` Test Images)

Comparison between [`results/fast_2000/`](results/fast_2000/benchmark_summary_new.csv) (`2,000` train images, `12` epochs) and [`results/full_4000/`](results/full_4000/benchmark_summary_new.csv) (`4,000` train images, up to `25` epochs with early stopping `patience=7`):

| Model | Scenario (Train / Ran / Best Ep) | PSNR (dB) ↑ | SSIM ↑ | MAE ($a^*b^*$) ↓ | T4 Latency (ms) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **CNN: ResNet-18 U-Net** | `fast_2000` (`2,000 / 12 / Ep 8`) | 23.40 ± 4.31 | 0.9124 ± 0.0676 | 9.01 ± 4.83 | 10.03 ± 0.41 |
| **CNN: ResNet-18 U-Net** | `full_4000` (`4,000 / 20 / Ep 13`) | 23.58 ± 4.11 | 0.9156 ± 0.0669 | 8.77 ± 4.51 | 9.97 ± 0.42 |
| **GAN: Pix2Pix cGAN** | `fast_2000` (`2,000 / 12 / Ep 7`) | 21.29 ± 3.52 | 0.8880 ± 0.0674 | 11.31 ± 5.14 | 10.48 ± 0.47 |
| **GAN: Pix2Pix cGAN** | `full_4000` (`4,000 / 16 / Ep 9`) | 21.96 ± 3.77 | 0.8897 ± 0.0794 | 10.41 ± 4.98 | 10.45 ± 0.55 |
| **Transformer: Swin-UNet** | `fast_2000` (`2,000 / 12 / Ep 11`) | 22.96 ± 4.28 | 0.9102 ± 0.0687 | 9.63 ± 5.25 | 21.43 ± 0.70 |
| **Transformer: Swin-UNet** | `full_4000` (`4,000 / 24 / Ep 17`) | 23.12 ± 4.26 | 0.9129 ± 0.0679 | 9.43 ± 5.06 | 21.41 ± 0.80 |

Across both scenarios (data size and epoch count both differ between scenarios), point estimates in `full_4000` moved favorably (notably `+0.67 dB` PSNR and `-0.90 MAE_ab` for Pix2Pix), though small shifts for CNN (`+0.18 dB`) and Swin-UNet (`+0.16 dB`) remain small relative to cross-image standard deviations (`±3.52` to `±4.31 dB`) and cannot be claimed statistically significant without a formal paired test. *(Note: interactively measured single-image latencies shown inside the Streamlit UI depend on host hardware, e.g., local CPU inference without CUDA, whereas the tables above report warmed Tesla T4 GPU pass timings.)*

---

## References

- Zhang, R., Isola, P., & Efros, A. A. (2016). *Colorful Image Colorization*. ECCV.
- Zhang, R., Zhu, J.-Y., Isola, P., Geng, X., Lin, A. S., Yu, T., & Efros, A. A. (2017). *Real-Time User-Guided Image Colorization with Learned Deep Priors* (SIGGRAPH17). ACM TOG.
- Isola, P., Zhu, J.-Y., Zhou, T., & Efros, A. A. (2017). *Image-to-Image Translation with Conditional Adversarial Networks*. CVPR.
- Liu, Z., et al. (2021). *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*. ICCV.
- Cao, H., et al. (2022). *Swin-Unet: Unet-like Pure Transformer for Medical Image Segmentation*. ECCV Workshops.
- Blau, Y., & Michaeli, T. (2018). *The Perception-Distortion Tradeoff*. CVPR.
