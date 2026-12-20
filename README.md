# 🎨 WarnaIn v3: Multi-Paradigm AI Image Colorization Benchmark

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg?style=flat&logo=pytorch)](https://pytorch.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B.svg?style=flat&logo=streamlit)](https://streamlit.io)
[![Color Space](https://img.shields.io/badge/Color%20Space-CIE%20L*a*b*-4F46E5.svg?style=flat)]()
[![Dataset](https://img.shields.io/badge/Dataset-COCO%202017-blue.svg?style=flat)](https://cocodataset.org)

**WarnaIn v3** is a modular Deep Learning & Computer Vision benchmarking studio for monochrome image colorization in **CIE $L^*a^*b^*$ color space**. Built to compare three fundamentally different Deep Learning paradigms head-to-head on identical inputs and evaluate **Model Behavior (LO3)** and **Deep Learning Limitations (LO4)**:

1. **CNN (Pixel Regression) — `ResNetUNetColorizer`**: Pre-trained ResNet-18 encoder (1-channel $L^*$ stem) + Progressive Transposed Convolution U-Net decoder trained with Smooth L1 + MSE.
2. **GAN (Adversarial Learning) — `Pix2PixColorizer`**: Conditional GAN pairing a U-Net generator with a **70×70 PatchGAN discriminator** operating on `[L*, a*b*]` (3 channels).
3. **Transformer (Self-Attention) — `TransformerColorizer`**: Pure-PyTorch **Swin-UNet** hierarchical architecture utilizing Windowed & Shifted-Window Multi-Head Self-Attention (`W-MSA` / `SW-MSA`) for long-range semantic coherence.

---

## 🌟 Key Features

* **Uniform Multi-Architecture I/O Contract:**
  * **Input:** Luminance tensor $L^*$ of shape `(B, 1, 224, 224)` normalized to `[-1, 1]`.
  * **Output:** Predicted chrominance tensor $a^*b^*$ of shape `(B, 2, 224, 224)` bounded to `[-1, 1]` via `Tanh`.
  * Because the full-resolution source $L^*$ luminance channel is retained untouched, fine edges, film grain, and structural textures remain lossless.
* **Head-to-Head 3-Model Comparison UI (`app/app.py`):**
  * **Sidebar Engine Selector:** Switch between `CNN: ResNet-18 U-Net`, `GAN: Pix2Pix cGAN`, and `Transformer: Swin-UNet`.
  * **4-Column Side-by-Side Benchmark (Tab 2):** Simultaneously renders `Input Grayscale (L*)`, `ResNet-18 U-Net`, `Pix2Pix GAN`, and `Swin-UNet ViT` with per-model **PSNR**, **SSIM**, **MAE ($a^*b^*$)**, and **Latency (ms)** cards plus LO3/LO4 insight summaries.
  * **Interactive Broadsheet Studio (Tab 1 & Tab 3):** Touch/drag Before–After comparison slider, 6 semantic category priors (`general`, `animals`, `architecture`, `landscapes`, `portraits`, `objects`), PNG download, and CIE $L^*a^*b^*$ channel + 2D gamut scatter inspector.
* **Automated 500-Image COCO Benchmark (`src/evaluate.py`):** Evaluates all 3 paradigms sequentially on identical batches and exports CSV & Markdown tables to `reports/`.
* **Interactive Training Notebook (`notebooks/WarnaIn_v3_Training_Benchmark.ipynb`):** Train and visualize each paradigm individually locally or on Google Colab / Kaggle GPU.

---

## 📂 Repository Structure

```text
WarnaIn/
├── app/
│   ├── __init__.py
│   ├── app.py                   # Editorial broadsheet Streamlit UI (3-Paradigm + Head-to-Head 4-Column)
│   └── components.py            # Before-After slider, metric cards, LO3/LO4 insights, CIE Lab inspector
├── src/
│   ├── __init__.py
│   ├── model.py                 # Multi-Architecture Factory (ResNetUNet, Pix2Pix, Transformer Swin-UNet)
│   ├── dataset.py               # Standardized [-1, 1] CIE L*a*b* PyTorch Dataset
│   ├── train.py                 # Multi-paradigm CLI training script
│   ├── evaluate.py              # Automated 500-image COCO 2017 benchmark (PSNR, SSIM, MAE ab, Latency)
│   └── utils.py                 # Float32 CIE Lab <-> RGB transforms, category priors, metrics
├── notebooks/
│   └── WarnaIn_v3_Training_Benchmark.ipynb  # Modular Jupyter / Colab training & evaluation pipeline
├── checkpoints/
│   └── README.md                # Weights directory (supports automatic fallback if untrained)
├── assets/
│   └── sample_images/           # Archival sample plates for instant studio testing
├── .streamlit/config.toml
├── streamlit_app.py             # Root entrypoint for Streamlit / Codespaces
├── requirements.txt             # Python dependencies
├── packages.txt                 # System packages for Streamlit Cloud
└── README.md
```

---

## 🚀 Quick Start

### 1. Install Dependencies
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

### 2. Launch the Web Studio
```bash
streamlit run streamlit_app.py
# or: streamlit run app/app.py
```
Open **[http://localhost:8501](http://localhost:8501)** in your browser.

---

## 🧪 Training & Quantitative Evaluation

### Train Any Paradigm via CLI or Notebook
```bash
# Train Model 1: CNN ResNet-18 U-Net
python -m src.train --engine resnet_unet --epochs 20 --batch_size 8 --device cuda

# Train Model 2: Pix2Pix cGAN (U-Net + PatchGAN 70x70)
python -m src.train --engine pix2pix --epochs 20 --batch_size 8 --device cuda

# Train Model 3: Swin-UNet Transformer
python -m src.train --engine transformer --epochs 20 --batch_size 8 --device cuda
```
Or open `notebooks/WarnaIn_v3_Training_Benchmark.ipynb` in VS Code / Google Colab.

### Run the 3-Paradigm Benchmark (COCO 2017 Test Split)
```bash
python src/evaluate.py --test_dir data/splits/test --max_samples 500 --img_size 224
```
Results are automatically saved to `reports/benchmark_summary.csv` and `reports/benchmark_table_bab4.md`.

---

## 📈 Benchmark Results (COCO 2017 Test Set — 500 Images, `224×224`)

| Model Family | Learning Paradigm | PSNR (dB) ↑ | SSIM ↑ | MAE ($a^*b^*$) ↓ | Latency (ms/frame) ↓ | Behavior & Limitation Summary (LO3 & LO4) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **CNN: ResNet-18 U-Net** | Pixel Regression (`Smooth L1 + MSE`) | **24.23 ± 4.12** | **0.9229 ± 0.0633** | **8.01 ± 4.09** | 115.51 ms | Sharpest edges & highest pixel fidelity; conservative saturation (*regression-to-the-mean*). |
| **GAN: Pix2Pix cGAN** | Adversarial (`U-Net + PatchGAN 70×70`) | 22.76 ± 3.86 | 0.9034 ± 0.0726 | 9.15 ± 4.03 | **115.36 ms** | Most vibrant & confident hues; lower PSNR illustrates the *perception–distortion tradeoff*. |
| **Transformer: Swin-UNet** | Windowed Self-Attention (`W-MSA / SW-MSA`) | 23.92 ± 3.94 | 0.9182 ± 0.0646 | 8.23 ± 3.93 | 180.94 ms | Strongest global semantic coherence across separated regions; higher attention latency. |

---

## 📜 References

* Zhang, R., Isola, P., & Efros, A. A. (2016). *Colorful Image Colorization*. ECCV.
* Isola, P., Zhu, J.-Y., Zhou, T., & Efros, A. A. (2017). *Image-to-Image Translation with Conditional Adversarial Networks (Pix2Pix)*. CVPR.
* Liu, Z., et al. (2021). *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*. ICCV.
* Cao, H., et al. (2022). *Swin-Unet: Unet-like Pure Transformer for Medical Image Segmentation*. ECCV Workshops.
* Blau, Y., & Michaeli, T. (2018). *The Perception-Distortion Tradeoff*. CVPR.
