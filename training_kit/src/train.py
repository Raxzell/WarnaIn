"""
WarnaIn Training Kit — Multi-Paradigm Training Pipeline.
Supports:
  - resnet_unet  (CNN ResNet-18 U-Net)
  - transformer  (Swin-UNet Windowed Self-Attention)
  - pix2pix      (Conditional GAN: U-Net Generator + 70x70 PatchGAN Discriminator)
  - all          (Sequential: resnet_unet -> transformer -> pix2pix)

Key guarantees:
  - Best checkpoint and early stopping (--patience) use identical criterion across all
    3 models: lowest validation MAE_ab (CIE a*b* error in [0, 128]).
  - Periodic resume checkpoints every N epochs + automatic resume after disconnect.
  - Pix2Pix saves Generator weights (with 'generator.' prefix) in pix2pix_best.pth
    for direct compatibility with main repo build_colorizer(), plus Discriminator
    separately in pix2pix_discriminator_best.pth.
  - Logs epoch CSVs, dual-line PNG loss curves, ETA estimates, and outputs/run_config.json.
"""

import argparse
import csv
import datetime
import functools
import json
import math
import os
import random
import shutil
import sys
import time
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

KIT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if KIT_ROOT not in sys.path:
    sys.path.insert(0, KIT_ROOT)

from src.dataset import ColorizationDataset, resolve_kit_data_dir
from src.model import (
    Pix2PixColorizer,
    build_untrained_colorizer,
    canonical_engine_key,
)
from src.utils import calculate_mae, calculate_psnr, calculate_ssim, tensor_to_rgb


ENGINE_ORDER = ("resnet_unet", "transformer", "pix2pix")
DEFAULT_LR = {
    "resnet_unet": 2e-4,
    "transformer": 1.5e-4,
    "pix2pix": 2e-4,
}


def resolve_kit_path(path_str: str) -> str:
    if os.path.isabs(path_str):
        return path_str
    return os.path.join(KIT_ROOT, path_str)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int, base_seed: int = 42) -> None:
    s = base_seed + worker_id
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def make_grad_scaler(use_amp: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=use_amp)
        except TypeError:
            pass
    return torch.cuda.amp.GradScaler(enabled=use_amp)


def autocast_ctx(device: torch.device, use_amp: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        try:
            return torch.amp.autocast(device_type=device.type, enabled=use_amp)
        except TypeError:
            pass
    return torch.cuda.amp.autocast(enabled=use_amp)


class RegressionColorizationLoss(nn.Module):
    def __init__(self, l1_weight: float = 0.7, mse_weight: float = 0.3):
        super().__init__()
        self.smooth_l1 = nn.SmoothL1Loss(beta=0.1)
        self.mse = nn.MSELoss()
        self.l1_weight = l1_weight
        self.mse_weight = mse_weight

    def forward(self, pred_ab: torch.Tensor, target_ab: torch.Tensor) -> torch.Tensor:
        return (self.l1_weight * self.smooth_l1(pred_ab, target_ab)) + (
            self.mse_weight * self.mse(pred_ab, target_ab)
        )


def format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}j {m:02d}m {s:02d}s"
    if m > 0:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def train_regression_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler,
    device: torch.device,
    use_amp: bool,
    epoch: int,
    total_epochs: int,
    engine_label: str,
) -> float:
    model.train()
    running_loss = 0.0
    n_samples = 0

    pbar = tqdm(dataloader, desc=f"[{engine_label}] Ep {epoch}/{total_epochs} Train", leave=False)
    for L_batch, ab_batch in pbar:
        L_batch = L_batch.to(device, non_blocking=(device.type == "cuda"))
        ab_batch = ab_batch.to(device, non_blocking=(device.type == "cuda"))

        optimizer.zero_grad(set_to_none=True)
        with autocast_ctx(device, use_amp):
            pred_ab = model(L_batch)
            loss = criterion(pred_ab, ab_batch)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = L_batch.size(0)
        running_loss += float(loss.item()) * bs
        n_samples += bs
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    return running_loss / max(1, n_samples)


def train_pix2pix_epoch(
    model: Pix2PixColorizer,
    dataloader: DataLoader,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
    scaler,
    device: torch.device,
    use_amp: bool,
    epoch: int,
    total_epochs: int,
    lambda_l1: float = 100.0,
) -> Tuple[float, float]:
    model.train()
    criterion_gan = nn.BCEWithLogitsLoss()
    criterion_l1 = nn.L1Loss()

    g_running = 0.0
    d_running = 0.0
    n_samples = 0

    pbar = tqdm(dataloader, desc=f"[pix2pix] Ep {epoch}/{total_epochs} Train", leave=False)
    for L_batch, ab_batch in pbar:
        L_batch = L_batch.to(device, non_blocking=(device.type == "cuda"))
        ab_batch = ab_batch.to(device, non_blocking=(device.type == "cuda"))

        # 1. Update 70x70 PatchGAN Discriminator
        opt_d.zero_grad(set_to_none=True)
        with autocast_ctx(device, use_amp):
            fake_ab = model.generator(L_batch)
            pred_real = model.discriminate(L_batch, ab_batch)
            real_labels = torch.ones_like(pred_real, device=device)
            loss_d_real = criterion_gan(pred_real, real_labels)

            pred_fake = model.discriminate(L_batch, fake_ab.detach())
            fake_labels = torch.zeros_like(pred_fake, device=device)
            loss_d_fake = criterion_gan(pred_fake, fake_labels)

            loss_d = 0.5 * (loss_d_real + loss_d_fake)

        scaler.scale(loss_d).backward()
        scaler.step(opt_d)

        # 2. Update U-Net Generator
        opt_g.zero_grad(set_to_none=True)
        with autocast_ctx(device, use_amp):
            pred_fake_g = model.discriminate(L_batch, fake_ab)
            real_labels_g = torch.ones_like(pred_fake_g, device=device)
            loss_g_gan = criterion_gan(pred_fake_g, real_labels_g)
            loss_g_l1 = criterion_l1(fake_ab, ab_batch) * lambda_l1
            loss_g = loss_g_gan + loss_g_l1

        scaler.scale(loss_g).backward()
        scaler.step(opt_g)
        scaler.update()

        bs = L_batch.size(0)
        g_running += float(loss_g.item()) * bs
        d_running += float(loss_d.item()) * bs
        n_samples += bs
        pbar.set_postfix({"G": f"{loss_g.item():.3f}", "D": f"{loss_d.item():.3f}"})

    return g_running / max(1, n_samples), d_running / max(1, n_samples)


@torch.no_grad()
def validate_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    engine: str,
    val_criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    lambda_l1: float = 100.0,
) -> Dict[str, float]:
    model.eval()
    running_loss = 0.0
    n_samples = 0
    mae_ab_scores: List[float] = []
    psnr_scores: List[float] = []
    ssim_scores: List[float] = []

    for L_batch, ab_batch in tqdm(dataloader, desc=f"[{engine}] Val", leave=False):
        L_batch = L_batch.to(device, non_blocking=(device.type == "cuda"))
        ab_batch = ab_batch.to(device, non_blocking=(device.type == "cuda"))

        with autocast_ctx(device, use_amp):
            pred_ab = model(L_batch)
            if engine == "pix2pix":
                loss = val_criterion(pred_ab, ab_batch) * lambda_l1
            else:
                loss = val_criterion(pred_ab, ab_batch)

        bs = L_batch.size(0)
        running_loss += float(loss.item()) * bs
        n_samples += bs

        pred_ab_f32 = pred_ab.float()
        L_f32 = L_batch.float()
        ab_f32 = ab_batch.float()

        for i in range(bs):
            orig_rgb = tensor_to_rgb(L_f32[i], ab_f32[i])
            pred_rgb = tensor_to_rgb(L_f32[i], pred_ab_f32[i])
            mae_ab_scores.append(calculate_mae(orig_rgb, pred_rgb, on_ab=True))
            psnr_scores.append(calculate_psnr(orig_rgb, pred_rgb))
            ssim_scores.append(calculate_ssim(orig_rgb, pred_rgb))

    return {
        "val_loss": running_loss / max(1, n_samples),
        "val_mae_ab": float(np.mean(mae_ab_scores)) if mae_ab_scores else float("inf"),
        "val_psnr_db": float(np.mean(psnr_scores)) if psnr_scores else 0.0,
        "val_ssim": float(np.mean(ssim_scores)) if ssim_scores else 0.0,
    }


def save_best_checkpoints(
    engine: str,
    model: nn.Module,
    out_dir: str,
    epoch: int,
    metrics: Dict[str, float],
    seed: int,
) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    saved_paths: List[str] = []
    common_meta = {
        "epoch": epoch,
        "arch": engine,
        "selection_metric": "val_mae_ab",
        "best_val_mae_ab": float(metrics["val_mae_ab"]),
        "val_loss": float(metrics["val_loss"]),
        "val_psnr": float(metrics["val_psnr_db"]),
        "val_ssim": float(metrics["val_ssim"]),
        "seed": seed,
        "trained_in": "training_kit",
    }

    if engine == "pix2pix":
        assert isinstance(model, Pix2PixColorizer)
        gen_path = os.path.join(out_dir, "pix2pix_best.pth")
        disc_path = os.path.join(out_dir, "pix2pix_discriminator_best.pth")

        # Keep 'generator.' prefix so main repo src/model.py:build_colorizer() loads all 88/110 keys
        gen_sd = {f"generator.{k}": v.detach().cpu() for k, v in model.generator.state_dict().items()}
        disc_sd = {f"discriminator.{k}": v.detach().cpu() for k, v in model.discriminator.state_dict().items()}

        torch.save({**common_meta, "model_state_dict": gen_sd, "component": "generator"}, gen_path)
        torch.save({**common_meta, "model_state_dict": disc_sd, "component": "discriminator"}, disc_path)
        saved_paths.extend([gen_path, disc_path])
    else:
        ckpt_path = os.path.join(out_dir, f"{engine}_best.pth")
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save({**common_meta, "model_state_dict": sd}, ckpt_path)
        saved_paths.append(ckpt_path)

    return saved_paths


def save_loss_csv_and_plot(
    engine: str,
    history: List[Dict],
    reports_dir: str,
    best_epoch: int,
    best_val_mae_ab: float,
) -> Tuple[str, str]:
    os.makedirs(reports_dir, exist_ok=True)
    csv_path = os.path.join(reports_dir, f"loss_{engine}.csv")
    png_path = os.path.join(reports_dir, f"loss_curve_{engine}.png")

    fieldnames = [
        "epoch",
        "train_loss",
        "val_loss",
        "val_mae_ab",
        "val_psnr_db",
        "val_ssim",
        "lr",
        "epoch_time_sec",
        "cumulative_time_sec",
    ]
    if engine == "pix2pix":
        fieldnames.extend(["train_g_loss", "train_d_loss"])

    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow({k: row.get(k, "") for k in fieldnames})

    if history:
        epochs = [r["epoch"] for r in history]
        tr_loss = [r["train_loss"] for r in history]
        va_loss = [r["val_loss"] for r in history]

        fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=150)
        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor("#FFFFFF")

        if engine == "pix2pix":
            tr_label = "Train Generator Loss\n(cGAN + 100·L1)"
            va_label = "Validation Recon Loss\n(100·L1 on a*b*)"
        else:
            tr_label = "Train Loss\n(Training Objective)"
            va_label = "Validation Loss\n(Validation Objective)"

        ax.plot(epochs, tr_loss, color="#1F4E78", linewidth=2.2, marker="o", markersize=4, label=tr_label)
        ax.plot(epochs, va_loss, color="#B84A39", linewidth=2.2, linestyle="--", marker="s", markersize=4, label=va_label)

        if best_epoch in epochs:
            idx = epochs.index(best_epoch)
            ax.axvline(best_epoch, color="#2E7D32", linestyle=":", linewidth=1.5, alpha=0.85)
            ax.scatter([best_epoch], [va_loss[idx]], color="#2E7D32", s=55, zorder=5)
            ax.annotate(
                f"Best Ep {best_epoch}\nVal MAE_ab={best_val_mae_ab:.2f}",
                xy=(best_epoch, va_loss[idx]),
                xytext=(8, 10),
                textcoords="offset points",
                fontsize=8.5,
                color="#1B5E20",
                bbox=dict(boxstyle="round,pad=0.25", fc="#F1F8E9", ec="#81C784", lw=0.8),
            )

        ax.set_title(
            f"WarnaIn Training Curve — {engine}\nBest Checkpoint Selected by Lowest Val MAE_ab",
            fontsize=11,
            fontweight="bold",
            pad=10,
        )
        ax.set_xlabel("Epoch", fontsize=9.5)
        ax.set_ylabel("Loss", fontsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.35, color="#B0B0B0")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=True, facecolor="#FAFAFA", edgecolor="#D0D0D0", fontsize=8.5, loc="best")
        fig.tight_layout()
        fig.savefig(png_path, dpi=150)
        plt.close(fig)

    return csv_path, png_path


def save_combined_loss_plot(histories: Dict[str, List[Dict]], reports_dir: str) -> Optional[str]:
    valid_items = [(k, v) for k, v in histories.items() if v]
    if len(valid_items) < 2:
        return None

    fig, axes = plt.subplots(1, len(valid_items), figsize=(5.4 * len(valid_items), 4.3), dpi=150)
    if len(valid_items) == 1:
        axes = [axes]
    fig.patch.set_facecolor("#FFFFFF")

    for ax, (engine, hist) in zip(axes, valid_items):
        epochs = [r["epoch"] for r in hist]
        ax.plot(epochs, [r["train_loss"] for r in hist], color="#1F4E78", lw=2.0, marker="o", ms=3.5, label="Train Loss\n(Epoch Mean)")
        ax.plot(epochs, [r["val_loss"] for r in hist], color="#B84A39", lw=2.0, ls="--", marker="s", ms=3.5, label="Validation Loss\n(Epoch Mean)")
        ax.set_title(f"{engine}\nVal MAE_ab min = {min(r['val_mae_ab'] for r in hist):.2f}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=9)
        ax.set_ylabel("Loss", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=7.8, loc="best")

    fig.suptitle("WarnaIn Training Kit — Training vs Validation Loss Across Paradigms", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path = os.path.join(reports_dir, "loss_curves_all.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def backup_to_drive(files_to_sync: List[str], out_dir: str, reports_dir: str, drive_backup_dir: Optional[str]) -> None:
    if not drive_backup_dir:
        return
    try:
        os.makedirs(drive_backup_dir, exist_ok=True)
        for src_path in files_to_sync:
            if not src_path or not os.path.isfile(src_path):
                continue
            for base in (out_dir, reports_dir, os.path.dirname(os.path.abspath(out_dir))):
                base_abs = os.path.abspath(base)
                src_abs = os.path.abspath(src_path)
                if src_abs.startswith(base_abs):
                    rel = os.path.relpath(src_abs, base_abs)
                    sub = os.path.basename(base_abs)
                    if base_abs == os.path.abspath(os.path.dirname(os.path.abspath(out_dir))):
                        dst = os.path.join(drive_backup_dir, os.path.basename(src_abs))
                    else:
                        dst = os.path.join(drive_backup_dir, sub, rel)
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy2(src_abs, dst)
                    break
    except Exception as e:
        print(f"[WARNING] Gagal sinkronisasi ke Drive ({drive_backup_dir}): {e}")


def train_single_engine(
    engine: str,
    args,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    out_dir: str,
    reports_dir: str,
    run_config_path: str,
    run_config: Dict,
) -> Dict:
    engine = canonical_engine_key(engine)
    lr = args.lr if args.lr is not None else DEFAULT_LR[engine]
    epochs = 2 if args.smoke else args.epochs
    patience = 999 if args.smoke else args.patience
    allow_resume = (not args.smoke) and (not args.no_resume)

    resume_dir = os.path.join(out_dir, "resume")
    os.makedirs(resume_dir, exist_ok=True)
    resume_path = os.path.join(resume_dir, f"{engine}_last.pth")

    model = build_untrained_colorizer(engine, pretrained_backbone=(not args.no_pretrained)).to(device)
    scaler = make_grad_scaler(use_amp)

    if engine == "pix2pix":
        assert isinstance(model, Pix2PixColorizer)
        opt_g = torch.optim.Adam(model.generator.parameters(), lr=lr, betas=(0.5, 0.999))
        opt_d = torch.optim.Adam(model.discriminator.parameters(), lr=lr, betas=(0.5, 0.999))
        sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=max(1, epochs), eta_min=max(lr * 0.1, 1e-6))
        sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=max(1, epochs), eta_min=max(lr * 0.1, 1e-6))
        val_criterion = nn.L1Loss()
        train_criterion = None
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)
        train_criterion = RegressionColorizationLoss(0.7, 0.3) if engine == "resnet_unet" else nn.SmoothL1Loss(beta=0.1)
        val_criterion = train_criterion

    start_epoch = 1
    best_val_mae_ab = float("inf")
    best_epoch = 0
    patience_counter = 0
    history: List[Dict] = []
    cumulative_time_sec = 0.0
    already_finished = False

    if allow_resume and os.path.isfile(resume_path):
        print(f"[RESUME] Memuat state checkpoint berkala dari: {resume_path}")
        state = torch.load(resume_path, map_location=device)
        model.load_state_dict(state["model_state_dict"])
        if engine == "pix2pix":
            opt_g.load_state_dict(state["opt_g_state_dict"])
            opt_d.load_state_dict(state["opt_d_state_dict"])
            sched_g.load_state_dict(state["sched_g_state_dict"])
            sched_d.load_state_dict(state["sched_d_state_dict"])
        else:
            optimizer.load_state_dict(state["optimizer_state_dict"])
            scheduler.load_state_dict(state["scheduler_state_dict"])
        if use_amp and state.get("scaler_state_dict"):
            scaler.load_state_dict(state["scaler_state_dict"])

        start_epoch = int(state["epoch"]) + 1
        best_val_mae_ab = float(state["best_val_mae_ab"])
        best_epoch = int(state["best_epoch"])
        patience_counter = int(state["patience_counter"])
        history = list(state.get("history", []))
        cumulative_time_sec = float(state.get("cumulative_time_sec", 0.0))

        best_ckpt_expected = os.path.join(out_dir, f"{engine}_best.pth")
        if (state.get("early_stopped", False) or start_epoch > epochs) and os.path.isfile(best_ckpt_expected):
            already_finished = True
            print(
                f"[RESUME] Engine '{engine}' sudah selesai sebelumnya "
                f"(epoch={state['epoch']}/{epochs}, best_val_mae_ab={best_val_mae_ab:.4f} di ep {best_epoch}). Skip."
            )

    if not already_finished:
        print("=" * 84)
        print(
            f" TRAINING ENGINE: {engine} | Epochs: {start_epoch}->{epochs} | "
            f"Train: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)} | "
            f"BS: {args.batch_size} | LR: {lr} | AMP: {use_amp} | Device: {device}"
        )
        print(" Selection Criterion: Lowest Validation MAE_ab (CIE a*b* [0, 128])")
        print("=" * 84)

        best_saved_paths: List[str] = []
        early_stopped = False

        for epoch in range(start_epoch, epochs + 1):
            t0 = time.perf_counter()

            if engine == "pix2pix":
                g_loss, d_loss = train_pix2pix_epoch(
                    model,
                    train_loader,
                    opt_g,
                    opt_d,
                    scaler,
                    device,
                    use_amp,
                    epoch,
                    epochs,
                    lambda_l1=args.lambda_l1,
                )
                sched_g.step()
                sched_d.step()
                current_lr = opt_g.param_groups[0]["lr"]
                train_loss = g_loss
            else:
                train_loss = train_regression_epoch(
                    model,
                    train_loader,
                    train_criterion,
                    optimizer,
                    scaler,
                    device,
                    use_amp,
                    epoch,
                    epochs,
                    engine_label=engine,
                )
                scheduler.step()
                current_lr = optimizer.param_groups[0]["lr"]

            val_metrics = validate_epoch(
                model,
                val_loader,
                engine,
                val_criterion,
                device,
                use_amp,
                lambda_l1=args.lambda_l1,
            )

            epoch_sec = time.perf_counter() - t0
            cumulative_time_sec += epoch_sec

            if not (math.isfinite(train_loss) and math.isfinite(val_metrics["val_loss"]) and math.isfinite(val_metrics["val_mae_ab"])):
                raise RuntimeError(
                    f"[FATAL] Non-finite loss/metric detected on engine '{engine}' at epoch {epoch}: "
                    f"train_loss={train_loss}, val={val_metrics}"
                )

            row = {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_metrics["val_loss"], 6),
                "val_mae_ab": round(val_metrics["val_mae_ab"], 4),
                "val_psnr_db": round(val_metrics["val_psnr_db"], 4),
                "val_ssim": round(val_metrics["val_ssim"], 5),
                "lr": round(current_lr, 8),
                "epoch_time_sec": round(epoch_sec, 2),
                "cumulative_time_sec": round(cumulative_time_sec, 2),
            }
            if engine == "pix2pix":
                row["train_g_loss"] = round(g_loss, 6)
                row["train_d_loss"] = round(d_loss, 6)
            history.append(row)

            improved = val_metrics["val_mae_ab"] < (best_val_mae_ab - 1e-4)
            if improved or best_epoch == 0:
                best_val_mae_ab = val_metrics["val_mae_ab"]
                best_epoch = epoch
                patience_counter = 0
                best_saved_paths = save_best_checkpoints(engine, model, out_dir, epoch, val_metrics, args.seed)
                status_tag = f"*BEST* -> saved {[os.path.basename(p) for p in best_saved_paths]}"
            else:
                patience_counter += 1
                status_tag = f"no improve ({patience_counter}/{patience})"

            avg_ep_sec = cumulative_time_sec / len(history)
            rem_epochs = max(0, epochs - epoch)
            eta_sec = avg_ep_sec * rem_epochs

            if engine == "pix2pix":
                loss_msg = f"G: {g_loss:.3f} D: {d_loss:.3f} | Val L1*100: {val_metrics['val_loss']:.3f}"
            else:
                loss_msg = f"Train: {train_loss:.4f} | Val: {val_metrics['val_loss']:.4f}"

            print(
                f"Ep [{epoch:02d}/{epochs:02d}] {loss_msg} | "
                f"Val MAE_ab: {val_metrics['val_mae_ab']:.3f} | PSNR: {val_metrics['val_psnr_db']:.2f}dB | "
                f"Time: {epoch_sec:.1f}s | ETA: {format_duration(eta_sec)} | {status_tag}"
            )

            will_stop = (patience_counter >= patience) or (epoch == epochs)
            if patience_counter >= patience:
                early_stopped = True
                print(f"[EARLY STOPPING] Val MAE_ab tidak membaik selama {patience} epoch berturut-turut.")

            # Save periodic resume checkpoint every N epochs or upon completion
            if (epoch % max(1, args.save_every) == 0) or will_stop:
                resume_payload = {
                    "epoch": epoch,
                    "target_epochs": epochs,
                    "completed": will_stop,
                    "early_stopped": early_stopped,
                    "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "scaler_state_dict": scaler.state_dict() if use_amp else None,
                    "best_val_mae_ab": best_val_mae_ab,
                    "best_epoch": best_epoch,
                    "patience_counter": patience_counter,
                    "history": history,
                    "cumulative_time_sec": cumulative_time_sec,
                    "seed": args.seed,
                }
                if engine == "pix2pix":
                    resume_payload["opt_g_state_dict"] = opt_g.state_dict()
                    resume_payload["opt_d_state_dict"] = opt_d.state_dict()
                    resume_payload["sched_g_state_dict"] = sched_g.state_dict()
                    resume_payload["sched_d_state_dict"] = sched_d.state_dict()
                else:
                    resume_payload["optimizer_state_dict"] = optimizer.state_dict()
                    resume_payload["scheduler_state_dict"] = scheduler.state_dict()

                torch.save(resume_payload, resume_path)
                csv_p, png_p = save_loss_csv_and_plot(engine, history, reports_dir, best_epoch, best_val_mae_ab)
                backup_to_drive(best_saved_paths + [resume_path, csv_p, png_p], out_dir, reports_dir, args.drive_backup_dir)

            if early_stopped:
                break

    csv_path, png_path = save_loss_csv_and_plot(engine, history, reports_dir, best_epoch, best_val_mae_ab)
    expected_best = os.path.join(out_dir, f"{engine}_best.pth")
    if not os.path.isfile(expected_best):
        raise RuntimeError(f"[ERROR] Checkpoint terbaik tidak terbentuk di {expected_best}")

    engine_summary = {
        "engine": engine,
        "lr": lr,
        "epochs_requested": epochs,
        "epochs_ran": len(history),
        "best_epoch": best_epoch,
        "best_val_mae_ab": round(best_val_mae_ab, 4),
        "total_time_sec": round(cumulative_time_sec, 2),
        "total_time_human": format_duration(cumulative_time_sec),
        "checkpoint_path": expected_best,
        "loss_csv": csv_path,
        "loss_curve_png": png_path,
        "history": history,
    }
    if engine == "pix2pix":
        engine_summary["discriminator_checkpoint_path"] = os.path.join(out_dir, "pix2pix_discriminator_best.pth")

    run_config.setdefault("models", {})[engine] = {k: v for k, v in engine_summary.items() if k != "history"}
    with open(run_config_path, mode="w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2)

    sync_list = [expected_best, csv_path, png_path, run_config_path, resume_path]
    if engine == "pix2pix":
        sync_list.append(engine_summary["discriminator_checkpoint_path"])
    backup_to_drive(sync_list, out_dir, reports_dir, args.drive_backup_dir)

    print(
        f"[DONE] {engine} | Total Waktu: {format_duration(cumulative_time_sec)} | "
        f"Best Ep {best_epoch} (Val MAE_ab={best_val_mae_ab:.4f})"
    )
    return engine_summary


def main():
    parser = argparse.ArgumentParser(description="WarnaIn Training Kit — Multi-Paradigm Trainer")
    parser.add_argument("--engine", type=str, default="all", choices=["resnet_unet", "pix2pix", "transformer", "all"])
    parser.add_argument("--data_dir", type=str, default=None, help="Root folder containing train/ and val/")
    parser.add_argument("--out_dir", type=str, default="outputs/checkpoints_new")
    parser.add_argument("--reports_dir", type=str, default="outputs/reports_new")
    parser.add_argument("--drive_backup_dir", type=str, default=None, help="Optional Google Drive folder to sync completed outputs")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_train_samples", type=int, default=0, help="0 = full 4000 train set")
    parser.add_argument("--max_val_samples", type=int, default=0, help="0 = full 500 val set")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lambda_l1", type=float, default=100.0)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--save_every", type=int, default=2, help="Save periodic resume state every N epochs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true", help="Enable CUDA FP16 mixed precision")
    parser.add_argument("--smoke", action="store_true", help="Smoke test: 100 images, 2 epochs, strict sanity checks")
    parser.add_argument("--no_resume", action="store_true", help="Ignore existing resume checkpoints")
    parser.add_argument("--no_pretrained", action="store_true", help="Disable ImageNet init for ResNet-18 backbone")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    seed_everything(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            print("[NOTICE] CUDA tidak tersedia; beralih ke CPU.")
            device = torch.device("cpu")
        else:
            device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    use_amp = bool(args.amp and device.type == "cuda")
    if args.amp and device.type != "cuda":
        print("[INFO] --amp diminta tetapi berjalan di CPU; AMP otomatis dinonaktifkan.")

    data_root = resolve_kit_data_dir(args.data_dir)
    train_dir = os.path.join(data_root, "train")
    val_dir = os.path.join(data_root, "val")

    max_train = 100 if args.smoke else (args.max_train_samples if args.max_train_samples > 0 else None)
    max_val = 40 if args.smoke else (args.max_val_samples if args.max_val_samples > 0 else None)

    out_dir = resolve_kit_path(args.out_dir)
    reports_dir = resolve_kit_path(args.reports_dir)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    run_config_path = os.path.join(os.path.dirname(os.path.abspath(out_dir)), "run_config.json")

    train_dataset = ColorizationDataset(
        split_dir=train_dir,
        image_size=(224, 224),
        is_training=True,
        max_samples=max_train,
        seed=args.seed,
    )
    val_dataset = ColorizationDataset(
        split_dir=val_dir,
        image_size=(224, 224),
        is_training=False,
        max_samples=max_val,
        seed=args.seed,
    )

    dl_gen = torch.Generator()
    dl_gen.manual_seed(args.seed)
    pin_mem = device.type == "cuda"
    persistent = args.num_workers > 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        persistent_workers=persistent,
        worker_init_fn=functools.partial(seed_worker, base_seed=args.seed),
        generator=dl_gen,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        persistent_workers=persistent,
        worker_init_fn=functools.partial(seed_worker, base_seed=args.seed + 1000),
    )

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    run_config = {
        "timestamp_utc": datetime.datetime.utcnow().isoformat() + "Z",
        "mode": "smoke_test" if args.smoke else "full_or_subset_training",
        "seed": args.seed,
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": str(device),
        "gpu_name": gpu_name,
        "amp": use_amp,
        "image_size": [224, 224],
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "patience": 999 if args.smoke else args.patience,
        "best_criterion": "lowest_val_mae_ab",
        "train_images_used": len(train_dataset),
        "val_images_used": len(val_dataset),
        "data_root": os.path.abspath(data_root),
        "models": {},
    }
    if os.path.isfile(run_config_path) and not args.smoke:
        try:
            with open(run_config_path, encoding="utf-8") as f:
                existing = json.load(f)
            if isinstance(existing, dict) and isinstance(existing.get("models"), dict):
                run_config["models"] = existing["models"]
        except Exception:
            pass

    engines = list(ENGINE_ORDER) if args.engine == "all" else [canonical_engine_key(args.engine)]
    histories_for_plot: Dict[str, List[Dict]] = {}
    t_all = time.perf_counter()

    for idx, eng in enumerate(engines):
        summary = train_single_engine(
            eng,
            args,
            train_loader,
            val_loader,
            device,
            use_amp,
            out_dir,
            reports_dir,
            run_config_path,
            run_config,
        )
        histories_for_plot[eng] = summary["history"]

        done_so_far = time.perf_counter() - t_all
        remaining = len(engines) - (idx + 1)
        if remaining > 0:
            est_left = (done_so_far / (idx + 1)) * remaining
            print(f"[PROGRESS] {idx + 1}/{len(engines)} model selesai ({format_duration(done_so_far)}). Estimasi sisa: {format_duration(est_left)}")

    combined_png = save_combined_loss_plot(histories_for_plot, reports_dir)
    if combined_png:
        backup_to_drive([combined_png, run_config_path], out_dir, reports_dir, args.drive_backup_dir)

    total_sec = time.perf_counter() - t_all
    run_config["overall_training_time_sec"] = round(total_sec, 2)
    run_config["overall_training_time_human"] = format_duration(total_sec)
    with open(run_config_path, mode="w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2)

    print(f"[ALL DONE] Total waktu seluruh model: {format_duration(total_sec)} | Config: {run_config_path}")


if __name__ == "__main__":
    main()
