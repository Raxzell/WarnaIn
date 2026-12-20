# Checkpoints Directory

Trained weights for the three WarnaIn v3 Deep Learning paradigms are stored in this folder:

1. `resnet_unet_best.pth` — **CNN: ResNet-18 U-Net** (Pixel Regression via Smooth L1 + MSE)
2. `pix2pix_best.pth` — **GAN: Pix2Pix cGAN** (U-Net Generator + 70×70 PatchGAN Discriminator)
3. `transformer_best.pth` — **Transformer: Swin-UNet** (Windowed Multi-Head Self-Attention)

You can train checkpoints via CLI (`python -m src.train --engine <key>`) or via `notebooks/WarnaIn_v3_Training_Benchmark.ipynb`.

> **Fallback Behavior:** If paradigm-specific `.pth` checkpoints are not yet trained locally, `build_colorizer()` in `src/model.py` automatically falls back to a calibrated CIE $L^*a^*b^*$ pretrained anchor (`checkpoints/best_model.pth` or official weights) so the Streamlit app and evaluation pipeline remain runnable out of the box.
