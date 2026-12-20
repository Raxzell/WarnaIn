# WarnaIn — Quantitative Benchmark (Trained Checkpoints in training_kit)

- **Evaluasi:** COCO 2017 Test Split (500 citra, seed=42, input `(B, 1, 224, 224)`)
- **Perangkat Pengukuran Latency:** `Tesla T4` (`cuda`, warm-up=10 iterasi)
- **Kebijakan Output:** Output mentah model (`training_kit` checkpoints, tanpa anchor `_SHARED_ANCHOR` & tanpa kalibrasi pasca-prediksi)

| Model | Paradigma | PSNR (dB) ↑ | SSIM ↑ | MAE_ab ↓ | Latency (ms/frame) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **CNN: ResNet-18 U-Net** | Pixel Regression (Smooth L1 + MSE) | 23.58 ± 4.11 | 0.9156 ± 0.0669 | 8.77 ± 4.51 | 9.97 ± 0.42 |
| **GAN: Pix2Pix cGAN** | Adversarial Learning (U-Net + PatchGAN 70x70) | 21.96 ± 3.77 | 0.8897 ± 0.0794 | 10.41 ± 4.98 | 10.45 ± 0.55 |
| **Transformer: Swin-UNet** | Windowed Multi-Head Self-Attention (W-MSA / SW-MSA) | 23.12 ± 4.26 | 0.9129 ± 0.0679 | 9.43 ± 5.06 | 21.41 ± 0.80 |
