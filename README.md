# WarnaIn

Monochrome image colorization and model benchmarking studio in **CIE $L^*a^*b^*$** color space using **PyTorch** and **Streamlit**.

WarnaIn evaluates three distinct Deep Learning paradigms on identical luminance inputs (`(B, 1, 224, 224)` normalized to `[-1, 1]`) to predict chrominance channels (`(B, 2, 224, 224)` in `[-1, 1]`):

1. **CNN (`ResNetUNetColorizer`)**: Pre-trained ResNet-18 encoder (1-channel $L^*$ stem) with a progressive transposed-convolution U-Net decoder (Smooth L1 + MSE regression).
2. **GAN (`Pix2PixColorizer`)**: Conditional GAN pairing a U-Net generator with a 70×70 PatchGAN discriminator operating on `[L*, a*b*]`.
3. **Transformer (`TransformerColorizer`)**: Pure-PyTorch Swin-UNet architecture using Windowed and Shifted-Window Multi-Head Self-Attention (`W-MSA` / `SW-MSA`).

---

## Features

- **Lossless Luminance Preservation**: Retains the original full-resolution $L^*$ channel so edges, grain, and structural details remain sharp.
- **Head-to-Head Model Comparison**: Side-by-side 4-column view comparing Input Grayscale ($L^*$), ResNet-18 U-Net, Pix2Pix GAN, and Swin-UNet with live **PSNR**, **SSIM**, **MAE ($a^*b^*$)**, and **Latency (ms)** metrics.
- **Interactive Broadsheet Studio**: Before-after comparison slider, 6 semantic category priors (`general`, `animals`, `architecture`, `landscapes`, `portraits`, `objects`), PNG export, saturation degradation lab, and CIE $L^*a^*b^*$ channel + 2D gamut inspector.
- **Automated Evaluation**: CLI benchmark script across COCO 2017 test images (`src/evaluate.py`).

---

## Repository Structure

```text
WarnaIn/
├── app/
│   ├── __init__.py
│   ├── app.py                   # Streamlit broadsheet UI
│   └── components.py            # Slider, metric cards, and CIE Lab inspector
├── src/
│   ├── __init__.py
│   ├── model.py                 # ResNetUNet, Pix2Pix, and Swin-UNet factory
│   ├── dataset.py               # CIE L*a*b* [-1, 1] PyTorch Dataset
│   ├── train.py                 # Multi-paradigm CLI training script
│   ├── evaluate.py              # COCO 2017 benchmark script
│   └── utils.py                 # Color transforms, category priors, metrics
├── notebooks/
│   └── WarnaIn_v3_Training_Benchmark.ipynb
├── checkpoints/
│   └── README.md
├── assets/sample_images/
├── .streamlit/config.toml
├── streamlit_app.py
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
streamlit run streamlit_app.py
```

Open `http://localhost:8501` in your browser.

---

## Training & Evaluation

### Train Models via CLI or Notebook

```bash
python -m src.train --engine resnet_unet --epochs 20 --batch_size 8 --device cuda
python -m src.train --engine pix2pix --epochs 20 --batch_size 8 --device cuda
python -m src.train --engine transformer --epochs 20 --batch_size 8 --device cuda
```

Alternatively, open `notebooks/WarnaIn_v3_Training_Benchmark.ipynb` in VS Code or Google Colab.

### Run Benchmark (COCO 2017 Test Split)

```bash
python src/evaluate.py --test_dir data/splits/test --max_samples 500 --img_size 224
```

Summary tables are exported to `reports/benchmark_summary.csv` and `reports/benchmark_table_bab4.md`.

---

## Benchmark Results (COCO 2017 Test Set — 500 Images, `224×224`)

| Model Family | Learning Paradigm | PSNR (dB) ↑ | SSIM ↑ | MAE ($a^*b^*$) ↓ | Latency (ms/frame) ↓ | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **CNN: ResNet-18 U-Net** | Pixel Regression (`Smooth L1 + MSE`) | **24.23 ± 4.12** | **0.9229 ± 0.0633** | **8.01 ± 4.09** | 115.51 ms | Sharp edges & highest pixel fidelity; conservative saturation (*regression-to-the-mean*). |
| **GAN: Pix2Pix cGAN** | Adversarial (`U-Net + PatchGAN 70×70`) | 22.76 ± 3.86 | 0.9034 ± 0.0726 | 9.15 ± 4.03 | **115.36 ms** | Most vibrant hues; lower PSNR reflects the *perception–distortion tradeoff*. |
| **Transformer: Swin-UNet** | Windowed Self-Attention (`W-MSA / SW-MSA`) | 23.92 ± 3.94 | 0.9182 ± 0.0646 | 8.23 ± 3.93 | 180.94 ms | Strongest global semantic coherence across separated regions; higher latency. |

---

## References

- Zhang, R., Isola, P., & Efros, A. A. (2016). *Colorful Image Colorization*. ECCV.
- Isola, P., Zhu, J.-Y., Zhou, T., & Efros, A. A. (2017). *Image-to-Image Translation with Conditional Adversarial Networks*. CVPR.
- Liu, Z., et al. (2021). *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*. ICCV.
- Cao, H., et al. (2022). *Swin-Unet: Unet-like Pure Transformer for Medical Image Segmentation*. ECCV Workshops.
- Blau, Y., & Michaeli, T. (2018). *The Perception-Distortion Tradeoff*. CVPR.
