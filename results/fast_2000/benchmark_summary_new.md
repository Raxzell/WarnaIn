# WarnaIn — Quantitative Benchmark (Trained Checkpoints in training_kit)

- **Evaluasi:** COCO 2017 Test Split (500 citra, seed=42, input `(B, 1, 224, 224)`)
- **Perangkat Pengukuran Latency:** `Tesla T4` (`cuda`, warm-up=10 iterasi)
- **Kebijakan Output:** Output mentah model (`training_kit` checkpoints, tanpa anchor `_SHARED_ANCHOR` & tanpa kalibrasi pasca-prediksi)

| Model | Paradigma | PSNR (dB) ↑ | SSIM ↑ | MAE_ab ↓ | Latency (ms/frame) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **CNN: ResNet-18 U-Net** | Pixel Regression (Smooth L1 + MSE) | 23.40 ± 4.31 | 0.9124 ± 0.0676 | 9.01 ± 4.83 | 10.03 ± 0.41 |
| **GAN: Pix2Pix cGAN** | Adversarial Learning (U-Net + PatchGAN 70x70) | 21.29 ± 3.52 | 0.8880 ± 0.0674 | 11.31 ± 5.14 | 10.48 ± 0.47 |
| **Transformer: Swin-UNet** | Windowed Multi-Head Self-Attention (W-MSA / SW-MSA) | 22.96 ± 4.28 | 0.9102 ± 0.0687 | 9.63 ± 5.25 | 21.43 ± 0.70 |
