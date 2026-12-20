"""
WarnaIn Training Kit — STRICT Quantitative & Visual Evaluation Script.

HARD RULE COMPLIANCE:
  - STRICT MODE ONLY: Stops immediately with FileNotFoundError/RuntimeError if any
    trained checkpoint is missing or incompatible. Never falls back to _SHARED_ANCHOR
    or checkpoints/best_model.pth.
  - RAW MODEL OUTPUT ONLY: Never applies post-prediction saturation scaling or
    apply_category_chroma_prior calibration.
  - IDENTICAL PROTOCOL TO MAIN REPO: Evaluates 224x224 tensor inference resized back
    to original test image dimensions via INTER_CUBIC + original L*, using identical
    PSNR, SSIM, and MAE_ab definitions on test split (500 images, seed 42).
"""

import argparse
import csv
import os
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

KIT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if KIT_ROOT not in sys.path:
    sys.path.insert(0, KIT_ROOT)

from src.dataset import resolve_kit_data_dir
from src.model import build_colorizer_strict
from src.utils import (
    calculate_mae,
    calculate_psnr,
    calculate_ssim,
    image_to_tensor,
    lab_to_rgb,
    rgb_to_lab,
)


PARADIGM_SPECS = [
    {
        "key": "resnet_unet",
        "name": "CNN: ResNet-18 U-Net",
        "paradigm": "Pixel Regression (Smooth L1 + MSE)",
    },
    {
        "key": "pix2pix",
        "name": "GAN: Pix2Pix cGAN",
        "paradigm": "Adversarial Learning (U-Net + PatchGAN 70x70)",
    },
    {
        "key": "transformer",
        "name": "Transformer: Swin-UNet",
        "paradigm": "Windowed Multi-Head Self-Attention (W-MSA / SW-MSA)",
    },
]

VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def resolve_kit_path(path_str: str) -> str:
    if os.path.isabs(path_str):
        return path_str
    return os.path.join(KIT_ROOT, path_str)


def collect_test_images(test_dir: str, max_samples: int = 500, seed: int = 42) -> List[str]:
    if not os.path.isdir(test_dir):
        raise FileNotFoundError(f"STRICT MODE: Test directory tidak ditemukan: '{test_dir}'")

    files: List[str] = []
    for root, _, fnames in os.walk(test_dir):
        for fname in fnames:
            if os.path.splitext(fname.lower())[1] in VALID_EXTS:
                files.append(os.path.join(root, fname))

    files = sorted(set(files), key=lambda p: os.path.relpath(p, test_dir).replace("\\", "/"))
    if not files:
        raise RuntimeError(f"STRICT MODE: Tidak ada citra valid di '{test_dir}'.")

    if max_samples > 0 and max_samples < len(files):
        rng = random.Random(seed)
        shuffled = list(files)
        rng.shuffle(shuffled)
        files = sorted(shuffled[:max_samples], key=lambda p: os.path.relpath(p, test_dir).replace("\\", "/"))

    return files


def infer_category(fpath: str, test_dir: str) -> str:
    rel = os.path.relpath(fpath, test_dir).replace("\\", "/")
    parts = rel.split("/")
    return parts[0] if len(parts) > 1 else "general"


def save_visual_comparison_figure(
    out_path: str,
    title: str,
    gray_rgb: np.ndarray,
    gt_rgb: np.ndarray,
    preds_by_key: Dict[str, Tuple[np.ndarray, float, float, float]],
) -> None:
    fig, axes = plt.subplots(1, 5, figsize=(17.5, 4.0), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")

    panels = [
        ("Input Grayscale (L*)", gray_rgb),
        ("Ground Truth (RGB)", gt_rgb),
        (
            f"1. ResNet-18 U-Net\nPSNR {preds_by_key['resnet_unet'][1]:.2f} | SSIM {preds_by_key['resnet_unet'][2]:.3f} | MAE {preds_by_key['resnet_unet'][3]:.1f}",
            preds_by_key["resnet_unet"][0],
        ),
        (
            f"2. Pix2Pix cGAN\nPSNR {preds_by_key['pix2pix'][1]:.2f} | SSIM {preds_by_key['pix2pix'][2]:.3f} | MAE {preds_by_key['pix2pix'][3]:.1f}",
            preds_by_key["pix2pix"][0],
        ),
        (
            f"3. Swin-UNet ViT\nPSNR {preds_by_key['transformer'][1]:.2f} | SSIM {preds_by_key['transformer'][2]:.3f} | MAE {preds_by_key['transformer'][3]:.1f}",
            preds_by_key["transformer"][0],
        ),
    ]

    for ax, (cap, img) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(cap, fontsize=8.8, fontweight="bold")
        ax.axis("off")

    fig.suptitle(title, fontsize=10.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def select_visual_indices(per_image_rows: List[Dict], num_total: int = 6) -> Tuple[List[int], int]:
    """
    Selects 5 diverse images across categories + 1 failure case (highest average MAE_ab).
    Returns (selected_indices, failure_idx).
    """
    if not per_image_rows:
        return [], -1

    failure_idx = int(
        max(
            range(len(per_image_rows)),
            key=lambda i: (
                per_image_rows[i]["mean_mae_ab"],
                -per_image_rows[i]["mean_psnr_db"],
            ),
        )
    )

    by_cat: Dict[str, List[int]] = {}
    for idx, r in enumerate(per_image_rows):
        if idx == failure_idx:
            continue
        by_cat.setdefault(r["category"], []).append(idx)

    selected: List[int] = []
    for cat in sorted(by_cat.keys()):
        if len(selected) >= num_total - 1:
            break
        candidates = sorted(by_cat[cat], key=lambda i: per_image_rows[i]["mean_mae_ab"])
        mid_pick = candidates[len(candidates) // 4]
        selected.append(mid_pick)

    idx_pool = [i for i in range(len(per_image_rows)) if i != failure_idx and i not in selected]
    for i in idx_pool:
        if len(selected) >= num_total - 1:
            break
        selected.append(i)

    selected.append(failure_idx)
    return selected[:num_total], failure_idx


def run_strict_benchmark(
    data_dir: Optional[str] = None,
    ckpt_dir: str = "outputs/checkpoints_new",
    reports_dir: str = "outputs/reports_new",
    img_size: int = 224,
    device: str = "auto",
    max_samples: int = 500,
    seed: int = 42,
    warmup_iters: int = 10,
) -> List[Dict]:
    if device == "auto":
        torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif device == "cuda":
        if not torch.cuda.is_available():
            print("[NOTICE] CUDA diminta tetapi tidak tersedia; beralih ke CPU.")
            torch_device = torch.device("cpu")
        else:
            torch_device = torch.device("cuda")
    else:
        torch_device = torch.device("cpu")

    device_desc = torch.cuda.get_device_name(0) if torch_device.type == "cuda" else "CPU"
    data_root = resolve_kit_data_dir(data_dir)
    test_dir = os.path.join(data_root, "test")
    resolved_ckpt_dir = resolve_kit_path(ckpt_dir)
    resolved_reports_dir = resolve_kit_path(reports_dir)
    visuals_dir = os.path.join(resolved_reports_dir, "visual_examples")
    os.makedirs(resolved_reports_dir, exist_ok=True)
    os.makedirs(visuals_dir, exist_ok=True)

    test_files = collect_test_images(test_dir, max_samples=max_samples, seed=seed)

    # STRICT load all 3 models (fails immediately if any checkpoint is missing/incompatible)
    models = {}
    for spec in PARADIGM_SPECS:
        k = spec["key"]
        models[k] = build_colorizer_strict(
            engine_key=k,
            ckpt_dir=resolved_ckpt_dir,
            device=str(torch_device),
        )

    print("=" * 84)
    print(" WARNAIN TRAINING KIT — STRICT BENCHMARK (RAW MODEL OUTPUT ONLY)")
    print(f" Device: {device_desc} ({torch_device}) | Test Images: {len(test_files)} | Input: (1, 1, {img_size}, {img_size})")
    print(f" Checkpoints: {resolved_ckpt_dir}")
    print("=" * 84)

    # Warm-up pass for stable latency measurement
    dummy_l = torch.zeros(1, 1, img_size, img_size, device=torch_device)
    with torch.no_grad():
        for m in models.values():
            for _ in range(max(1, warmup_iters)):
                _ = m(dummy_l)
        if torch_device.type == "cuda":
            torch.cuda.synchronize()

    metrics_tracker = {
        spec["key"]: {"psnr": [], "ssim": [], "mae_ab": [], "latency_ms": []}
        for spec in PARADIGM_SPECS
    }
    per_image_rows: List[Dict] = []

    with torch.no_grad():
        for fpath in tqdm(test_files, desc="Strict Evaluation (Raw Outputs)"):
            with Image.open(fpath) as im:
                orig_np = np.array(im.convert("RGB"), dtype=np.uint8)
            orig_h, orig_w = orig_np.shape[:2]

            L_orig, _ = rgb_to_lab(orig_np)
            L_tensor, _, _ = image_to_tensor(
                orig_np,
                target_size=(img_size, img_size),
                preserve_aspect=False,
            )
            L_tensor = L_tensor.to(torch_device)

            rel_path = os.path.relpath(fpath, test_dir).replace("\\", "/")
            img_row = {
                "image_relpath": rel_path,
                "category": infer_category(fpath, test_dir),
                "orig_width": orig_w,
                "orig_height": orig_h,
            }

            maes_this_img: List[float] = []
            psnrs_this_img: List[float] = []

            for spec in PARADIGM_SPECS:
                k = spec["key"]
                model = models[k]

                if torch_device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()

                pred_ab = model(L_tensor)

                if torch_device.type == "cuda":
                    torch.cuda.synchronize()
                latency_ms = (time.perf_counter() - t0) * 1000.0

                pred_ab_np = pred_ab.squeeze(0).float().cpu().numpy().transpose(1, 2, 0)
                ab_full = cv2.resize(pred_ab_np, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
                # RAW OUTPUT ONLY: no apply_category_chroma_prior or post-prediction scaling
                colorized_rgb = lab_to_rgb(L_orig, ab_full)

                psnr = calculate_psnr(orig_np, colorized_rgb)
                ssim = calculate_ssim(orig_np, colorized_rgb)
                mae_ab = calculate_mae(orig_np, colorized_rgb, on_ab=True)

                metrics_tracker[k]["psnr"].append(psnr)
                metrics_tracker[k]["ssim"].append(ssim)
                metrics_tracker[k]["mae_ab"].append(mae_ab)
                metrics_tracker[k]["latency_ms"].append(latency_ms)

                img_row[f"psnr_{k}"] = round(psnr, 4)
                img_row[f"ssim_{k}"] = round(ssim, 5)
                img_row[f"mae_ab_{k}"] = round(mae_ab, 4)
                img_row[f"latency_ms_{k}"] = round(latency_ms, 3)

                maes_this_img.append(mae_ab)
                psnrs_this_img.append(psnr)

            img_row["mean_mae_ab"] = round(float(np.mean(maes_this_img)), 4)
            img_row["mean_psnr_db"] = round(float(np.mean(psnrs_this_img)), 4)
            per_image_rows.append(img_row)

    # Save per_image_metrics.csv
    per_img_csv = os.path.join(resolved_reports_dir, "per_image_metrics.csv")
    with open(per_img_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_image_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_image_rows)

    # Generate 6 visual comparisons from exact same test images (5 diverse + 1 failure case)
    selected_indices, failure_idx = select_visual_indices(per_image_rows, num_total=6)
    contact_rows = []
    with torch.no_grad():
        for rank, img_idx in enumerate(selected_indices, start=1):
            row_info = per_image_rows[img_idx]
            fpath = os.path.join(test_dir, row_info["image_relpath"])
            with Image.open(fpath) as im:
                orig_np = np.array(im.convert("RGB"), dtype=np.uint8)
            orig_h, orig_w = orig_np.shape[:2]
            L_orig, _ = rgb_to_lab(orig_np)
            gray_rgb = lab_to_rgb(L_orig, np.zeros((orig_h, orig_w, 2), dtype=np.float32))
            L_tensor, _, _ = image_to_tensor(orig_np, target_size=(img_size, img_size), preserve_aspect=False)
            L_tensor = L_tensor.to(torch_device)

            preds_for_plot = {}
            for spec in PARADIGM_SPECS:
                k = spec["key"]
                pred_ab = models[k](L_tensor)
                pred_ab_np = pred_ab.squeeze(0).float().cpu().numpy().transpose(1, 2, 0)
                ab_full = cv2.resize(pred_ab_np, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
                pred_rgb = lab_to_rgb(L_orig, ab_full)
                preds_for_plot[k] = (
                    pred_rgb,
                    row_info[f"psnr_{k}"],
                    row_info[f"ssim_{k}"],
                    row_info[f"mae_ab_{k}"],
                )

            is_fail = (img_idx == failure_idx)
            tag = "failure_case" if is_fail else f"sample_{rank:02d}"
            fig_name = f"{tag}_{row_info['category']}.png"
            fig_path = os.path.join(visuals_dir, fig_name)
            fig_title = (
                f"Sample {rank} ({'FAILURE CASE — Highest MAE_ab' if is_fail else row_info['category']}): "
                f"{row_info['image_relpath']}"
            )
            save_visual_comparison_figure(fig_path, fig_title, gray_rgb, orig_np, preds_for_plot)
            contact_rows.append((fig_title, gray_rgb, orig_np, preds_for_plot))

    if contact_rows:
        fig, axes = plt.subplots(len(contact_rows), 5, figsize=(16.5, 3.3 * len(contact_rows)), dpi=130)
        if len(contact_rows) == 1:
            axes = np.expand_dims(axes, axis=0)
        fig.patch.set_facecolor("#FFFFFF")
        col_headers = ["Input Grayscale (L*)", "Ground Truth", "1. ResNet-18 U-Net", "2. Pix2Pix cGAN", "3. Swin-UNet ViT"]
        for r_idx, (row_title, g_img, gt_img, preds) in enumerate(contact_rows):
            row_imgs = [g_img, gt_img, preds["resnet_unet"][0], preds["pix2pix"][0], preds["transformer"][0]]
            for c_idx, img in enumerate(row_imgs):
                ax = axes[r_idx, c_idx]
                ax.imshow(img)
                if r_idx == 0:
                    ax.set_title(col_headers[c_idx], fontsize=10, fontweight="bold")
                if c_idx == 0:
                    ax.set_ylabel(
                        "FAILURE CASE" if "FAILURE CASE" in row_title else f"Sample {r_idx + 1}",
                        fontsize=9.5,
                        fontweight="bold",
                    )
                    ax.set_xticks([])
                    ax.set_yticks([])
                else:
                    ax.axis("off")
        fig.suptitle(
            "6 Test Visual Comparisons (Same COCO Images — Trained in training_kit, Raw Outputs)",
            fontsize=12,
            fontweight="bold",
            y=1.005,
        )
        fig.tight_layout()
        fig.savefig(os.path.join(resolved_reports_dir, "comparison_6_samples.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)

    # Export summary CSV and Markdown
    summary_rows: List[Dict] = []
    origin_note = (
        f"Checkpoints trained inside training_kit ({resolved_ckpt_dir}); "
        "strict raw output without post-prediction chroma calibration"
    )
    for spec in PARADIGM_SPECS:
        k = spec["key"]
        m = metrics_tracker[k]
        psnr_mean, psnr_std = float(np.mean(m["psnr"])), float(np.std(m["psnr"]))
        ssim_mean, ssim_std = float(np.mean(m["ssim"])), float(np.std(m["ssim"]))
        mae_mean, mae_std = float(np.mean(m["mae_ab"])), float(np.std(m["mae_ab"]))
        lat_mean, lat_std = float(np.mean(m["latency_ms"])), float(np.std(m["latency_ms"]))

        summary_rows.append(
            {
                "Engine_Key": k,
                "Model_Name": spec["name"],
                "Paradigm": spec["paradigm"],
                "Test_Images": len(test_files),
                "Device": device_desc,
                "PSNR_Mean_dB": round(psnr_mean, 2),
                "PSNR_Std_dB": round(psnr_std, 2),
                "PSNR_dB_Mean_Std": f"{psnr_mean:.2f} ± {psnr_std:.2f}",
                "SSIM_Mean": round(ssim_mean, 4),
                "SSIM_Std": round(ssim_std, 4),
                "SSIM_Mean_Std": f"{ssim_mean:.4f} ± {ssim_std:.4f}",
                "MAE_ab_Mean": round(mae_mean, 2),
                "MAE_ab_Std": round(mae_std, 2),
                "MAE_ab_Mean_Std": f"{mae_mean:.2f} ± {mae_std:.2f}",
                "Latency_Mean_ms": round(lat_mean, 2),
                "Latency_Std_ms": round(lat_std, 2),
                "Latency_ms_Mean_Std": f"{lat_mean:.2f} ± {lat_std:.2f}",
                "Weight_Source": "training_kit_checkpoints",
                "Source_Notes": origin_note,
            }
        )

    csv_path = os.path.join(resolved_reports_dir, "benchmark_summary_new.csv")
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    md_lines = [
        "# WarnaIn — Quantitative Benchmark (Trained Checkpoints in training_kit)",
        "",
        f"- **Evaluasi:** COCO 2017 Test Split ({len(test_files)} citra, seed={seed}, input `(B, 1, {img_size}, {img_size})`)",
        f"- **Perangkat Pengukuran Latency:** `{device_desc}` (`{torch_device}`, warm-up={warmup_iters} iterasi)",
        "- **Kebijakan Output:** Output mentah model (`training_kit` checkpoints, tanpa anchor `_SHARED_ANCHOR` & tanpa kalibrasi pasca-prediksi)",
        "",
        "| Model | Paradigma | PSNR (dB) ↑ | SSIM ↑ | MAE_ab ↓ | Latency (ms/frame) ↓ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in summary_rows:
        md_lines.append(
            f"| **{r['Model_Name']}** | {r['Paradigm']} | {r['PSNR_dB_Mean_Std']} | "
            f"{r['SSIM_Mean_Std']} | {r['MAE_ab_Mean_Std']} | {r['Latency_ms_Mean_Std']} |"
        )
    md_content = "\n".join(md_lines) + "\n"

    md_path = os.path.join(resolved_reports_dir, "benchmark_summary_new.md")
    with open(md_path, mode="w", encoding="utf-8") as f:
        f.write(md_content)

    print(f"[SUCCESS] Summary CSV  : {csv_path}")
    print(f"[SUCCESS] Summary MD   : {md_path}")
    print(f"[SUCCESS] Per-Image CSV: {per_img_csv}")
    print(f"[SUCCESS] 6 Visuals    : {visuals_dir}")
    return summary_rows


def main():
    parser = argparse.ArgumentParser(description="WarnaIn Training Kit — STRICT Benchmark Evaluation")
    parser.add_argument("--data_dir", type=str, default=None, help="Root folder containing test/")
    parser.add_argument("--ckpt_dir", type=str, default="outputs/checkpoints_new")
    parser.add_argument("--reports_dir", type=str, default="outputs/reports_new")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--max_samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()

    run_strict_benchmark(
        data_dir=args.data_dir,
        ckpt_dir=args.ckpt_dir,
        reports_dir=args.reports_dir,
        img_size=args.img_size,
        device=args.device,
        max_samples=args.max_samples,
        seed=args.seed,
        warmup_iters=args.warmup,
    )


if __name__ == "__main__":
    main()
