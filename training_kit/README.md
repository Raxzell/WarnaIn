# WarnaIn Training Kit (Google Colab / Kaggle GPU)

Paket mandiri ini dibuat untuk melatih dan mengevaluasi tiga paradigma model pewarnaan citra **CIE `L*a*b*`** (`resnet_unet`, `transformer`, `pix2pix`) di GPU Google Colab / Kaggle, terpisah sepenuhnya dari aplikasi utama agar kode dan laporan produksi tetap aman.

---

## Prinsip Penting Kit Ini

1. **Tanpa Anchor / `best_model.pth`:** Kit ini **tidak memuat** `checkpoints/best_model.pth` (`siggraph17_unet`) maupun `_SHARED_ANCHOR`. Ketiga model dilatih dari bobotnya sendiri (ditambah inisialisasi ImageNet ResNet-18 untuk encoder `resnet_unet`).
2. **Output Mentah Tanpa Kalibrasi Pasca-Prediksi:** Benchmark di `src/evaluate.py` mengevaluasi **output mentah model** (`pred_ab` langsung dari jaringan pada resolusi `224×224`, lalu di-resize `INTER_CUBIC` ke ukuran asli + digabung dengan `L*` asli), **tanpa** pemrosesan prior kategori (`apply_category_chroma_prior`) maupun penguatan saturasi pasca-prediksi.
3. **Kriteria Seleksi Model Seragam (`val_mae_ab`):** Karena loss adversarial Pix2Pix tidak sebanding secara numerik dengan Smooth L1 + MSE pada CNN/Transformer, **ketiga model** memilih checkpoint terbaik (`*_best.pth`) dan early stopping berdasarkan metrik evaluasi validasi yang sama: **`val_mae_ab` terendah**.
4. **Protokol Evaluasi Identik dengan Repo Asli:** Saat `--resize 256` digunakan pada `prepare_data.py`, pengecilan gambar **hanya diterapkan ke `train/` dan `val/`**, sedangkan `test/` (`500` citra) **selalu dipertahankan pada resolusi asli** dengan rumus PSNR, SSIM, dan `MAE_ab` yang identik dengan `src/evaluate.py` di repo utama.

---

## Struktur `training_kit/`

```text
training_kit/
├── src/
│   ├── __init__.py
│   ├── model.py          # Arsitektur 3 model (strict loader, tanpa anchor)
│   ├── dataset.py        # Loader CIE Lab [-1, 1] + subsampling deterministik seed=42
│   ├── train.py          # Training AMP, smoke test, periodic resume, log CSV & PNG, run_config.json
│   ├── evaluate.py       # Benchmark STRICT 500 citra test + per_image_metrics.csv + 6 visual PNG
│   └── utils.py          # Konversi CIE Lab & metrik identik repo utama
├── notebook/
│   └── WarnaIn_Colab_Training.ipynb
├── data/
│   └── prepare_data.py   # Pengemas data/splits/ menjadi data_splits.zip (test tetap resolusi asli)
├── outputs/
│   ├── checkpoints_new/
│   └── reports_new/
├── data_splits.zip       # Paket dataset siap upload ke Drive (train & val 256-resized, test asli)
├── requirements_training.txt
└── README.md
```

---

## Langkah Penggunaan (Step-by-Step)

### 1. Siapkan `data_splits.zip` (Jika Belum Ada atau Ingin Versi Resolusi Penuh)

File `training_kit/data_splits.zip` yang dibuat dengan `--resize 256` (`train` & `val` diperkecil proporsional ke sisi pendek 256px; `test` tetap resolusi asli) sudah siap pakai. Jika ingin mengemas ulang tanpa resize (`777 MB` asli):

```powershell
cd d:\WarnaIn
python training_kit/data/prepare_data.py
```

Atau versi hemat kuota upload dengan `--resize 256`:

```powershell
python training_kit/data/prepare_data.py --resize 256
```

### 2. Upload ke Google Drive

1. Kompres folder `training_kit/` menjadi `training_kit.zip` (bila belum ada `data_splits.zip` di dalam zip tersebut, upload juga `data_splits.zip` terpisah).
2. Buat folder baru di Google Drive Anda: **`MyDrive/WarnaIn_Colab/`**.
3. Upload ke folder tersebut:
   - `training_kit.zip` (atau folder `training_kit/`)
   - `data_splits.zip` (jika belum masuk di dalam `training_kit.zip`)

### 3. Jalankan Notebook di Google Colab

1. Buka Google Colab → upload [WarnaIn_Colab_Training.ipynb](notebook/WarnaIn_Colab_Training.ipynb).
2. Aktifkan GPU: **Runtime → Change runtime type → T4 GPU**.
3. Di **Sel 1**, pilih skenario:
   - `"fast"` *(rekomendasi awal)*: `2.000` citra, `12` epoch, `batch_size=16`, AMP aktif, `num_workers=2`.
   - `"full"` *(benchmark penuh)*: `4.000` citra, `25` epoch, `patience=7`.
4. Jalankan sel berurutan dari **Sel 1** sampai **Sel 8**:
   - **Sel 4** menyalin `data_splits.zip` ke disk lokal `/content/` sebelum diekstrak (training **tidak pernah** membaca langsung dari Drive).
   - **Sel 5** menjalankan smoke test (`100` citra, `2` epoch) dan langsung berhenti jika ada masalah.
   - **Sel 6** melatih `resnet_unet` → `transformer` → `pix2pix` berurutan, otomatis menyimpan resume berkala & mencadangkan hasil tiap selesai model ke Drive.
   - **Sel 7** mengevaluasi secara STRICT (`raw outputs`) pada `500` citra `test/`.
   - **Sel 8** membungkus seluruh hasil ke `MyDrive/WarnaIn_Colab/outputs_colab.zip`.

### 4. Download Hasil ke Lokal

1. Unduh `outputs_colab.zip` dari `MyDrive/WarnaIn_Colab/`.
2. Ekstrak isinya ke `d:\WarnaIn\training_kit\outputs\` sehingga berisi:
   - `training_kit/outputs/checkpoints_new/resnet_unet_best.pth`
   - `training_kit/outputs/checkpoints_new/pix2pix_best.pth` *(Generator dengan prefix `generator.`)*
   - `training_kit/outputs/checkpoints_new/pix2pix_discriminator_best.pth` *(Discriminator terpisah)*
   - `training_kit/outputs/checkpoints_new/transformer_best.pth`
   - `training_kit/outputs/reports_new/benchmark_summary_new.csv`, `benchmark_summary_new.md`, `per_image_metrics.csv`, kurva loss, dan `visual_examples/`
   - `training_kit/outputs/run_config.json`

---

## PASANG HASIL KE REPO UTAMA

Setelah puas dengan hasil di Colab, jalankan langkah berikut secara berurutan di root `d:\WarnaIn` (jangan hapus checkpoint lama terlebih dahulu):

1. **Backup `reports/benchmark_summary.csv` lama:**
   ```powershell
   Copy-Item d:\WarnaIn\reports\benchmark_summary.csv d:\WarnaIn\reports\benchmark_summary_old.csv
   ```

2. **Salin 3 file `.pth` terbaik dari `training_kit/outputs/checkpoints_new/` ke `checkpoints/`** *(jangan hapus `checkpoints/best_model.pth`)*:
   ```powershell
   Copy-Item d:\WarnaIn\training_kit\outputs\checkpoints_new\resnet_unet_best.pth d:\WarnaIn\checkpoints\
   Copy-Item d:\WarnaIn\training_kit\outputs\checkpoints_new\pix2pix_best.pth d:\WarnaIn\checkpoints\
   Copy-Item d:\WarnaIn\training_kit\outputs\checkpoints_new\transformer_best.pth d:\WarnaIn\checkpoints\
   ```
   *(Opsional: Anda juga dapat menyalin `pix2pix_discriminator_best.pth` untuk arsip.)*

3. **Jalankan `evaluate.py` milik repo asli untuk angka resmi, lalu bandingkan dengan `benchmark_summary_new.csv`:**
   ```powershell
   python d:\WarnaIn\src\evaluate.py --device cpu --max_samples 500
   ```
   Bandingkan kolom `PSNR_dB`, `SSIM`, dan `MAE_ab` di `reports/benchmark_summary.csv` terhadap `training_kit/outputs/reports_new/benchmark_summary_new.csv` *(catatan: perbedaan sangat tipis pada `SSIM` bisa terjadi jika lingkungan Colab memakai `scikit-image` sedangkan lokal memakai fallback OpenCV; `PSNR` dan `MAE_ab` identik).*

4. **Verifikasi manual bahwa app memuat checkpoint baru (bukan anchor):**
   Jalankan pengecekan singkat atau buka Streamlit app dan perhatikan log terminal:
   ```powershell
   python -c "from src.model import build_colorizer; [print(k, 'custom=', build_colorizer(k).has_custom_checkpoint) for k in ('resnet_unet','pix2pix','transformer')]"
   streamlit run d:\WarnaIn\app\app.py
   ```
   Pastikan konsol mencetak `[INFO] Loaded custom <engine> checkpoint from ...\checkpoints\<engine>_best.pth` dan `custom= True` untuk ketiganya.
