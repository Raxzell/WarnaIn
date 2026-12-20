"""
WarnaIn v3 - Training Pipeline
Supports training all 3 Deep Learning paradigms on standardized CIE L*a*b* [-1, 1] tensors:
  - resnet_unet: CNN ResNet-18 U-Net (Smooth L1 + MSE pixel regression)
  - pix2pix:     Conditional GAN (U-Net Generator + 70x70 PatchGAN Discriminator)
  - transformer: Vision Transformer Swin-UNet (Windowed Multi-Head Self-Attention)
"""

import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import ColorizationDataset, VALID_CATEGORIES
from src.model import ResNetUNetColorizer, Pix2PixColorizer, TransformerColorizer
from src.utils import calculate_psnr, calculate_ssim, tensor_to_rgb


class ColorizationLoss(nn.Module):
    """
    Combined Pixel Regression Loss:
    Smooth L1 (robust to outliers) + MSE Loss (structural fidelity).
    """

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


def train_regression_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    total_epochs: int,
) -> float:
    model.train()
    running_loss = 0.0

    pbar = tqdm(dataloader, desc=f"Epoch [{epoch}/{total_epochs}] Train", leave=False)
    for L_batch, ab_batch in pbar:
        L_batch = L_batch.to(device)
        ab_batch = ab_batch.to(device)

        optimizer.zero_grad()
        pred_ab = model(L_batch)
        loss = criterion(pred_ab, ab_batch)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * L_batch.size(0)
        pbar.set_postfix({"Loss": f"{loss.item():.4f}"})

    return running_loss / max(1, len(dataloader.dataset))


def train_pix2pix_epoch(
    model: Pix2PixColorizer,
    dataloader: DataLoader,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    lambda_l1: float = 100.0,
) -> tuple:
    model.train()
    criterion_gan = nn.BCEWithLogitsLoss()
    criterion_l1 = nn.L1Loss()
    g_running, d_running = 0.0, 0.0

    pbar = tqdm(dataloader, desc=f"Epoch [{epoch}/{total_epochs}] Pix2Pix", leave=False)
    for L_batch, ab_batch in pbar:
        L_batch = L_batch.to(device)
        ab_batch = ab_batch.to(device)

        # 1. Update 70x70 PatchGAN Discriminator
        opt_d.zero_grad()
        fake_ab = model.generator(L_batch)
        pred_real = model.discriminate(L_batch, ab_batch)
        real_labels = torch.ones_like(pred_real, device=device)
        loss_d_real = criterion_gan(pred_real, real_labels)

        pred_fake = model.discriminate(L_batch, fake_ab.detach())
        fake_labels = torch.zeros_like(pred_fake, device=device)
        loss_d_fake = criterion_gan(pred_fake, fake_labels)

        loss_d = 0.5 * (loss_d_real + loss_d_fake)
        loss_d.backward()
        opt_d.step()

        # 2. Update U-Net Generator
        opt_g.zero_grad()
        pred_fake_g = model.discriminate(L_batch, fake_ab)
        loss_g = criterion_gan(pred_fake_g, real_labels) + (criterion_l1(fake_ab, ab_batch) * lambda_l1)
        loss_g.backward()
        opt_g.step()

        g_running += loss_g.item() * L_batch.size(0)
        d_running += loss_d.item() * L_batch.size(0)
        pbar.set_postfix({"G": f"{loss_g.item():.3f}", "D": f"{loss_d.item():.3f}"})

    n = max(1, len(dataloader.dataset))
    return g_running / n, d_running / n


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple:
    model.eval()
    running_loss = 0.0
    psnr_scores = []
    ssim_scores = []

    with torch.no_grad():
        for L_batch, ab_batch in tqdm(dataloader, desc="Validating", leave=False):
            L_batch = L_batch.to(device)
            ab_batch = ab_batch.to(device)

            pred_ab = model(L_batch)
            loss = criterion(pred_ab, ab_batch)
            running_loss += loss.item() * L_batch.size(0)

            for i in range(min(4, L_batch.size(0))):
                orig_rgb = tensor_to_rgb(L_batch[i], ab_batch[i])
                pred_rgb = tensor_to_rgb(L_batch[i], pred_ab[i])
                psnr_scores.append(calculate_psnr(orig_rgb, pred_rgb))
                ssim_scores.append(calculate_ssim(orig_rgb, pred_rgb))

    val_loss = running_loss / max(1, len(dataloader.dataset))
    mean_psnr = float(np.mean(psnr_scores)) if psnr_scores else 0.0
    mean_ssim = float(np.mean(ssim_scores)) if ssim_scores else 0.0
    return val_loss, mean_psnr, mean_ssim


def run_training(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        print("[NOTICE] CUDA requested but not available in this PyTorch build. Falling back to CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    engine = args.engine.lower().strip()
    print(f"[INFO] WarnaIn v3 Training Starting | Engine: {engine} | Device: {device}")
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    category = getattr(args, "category", "general")
    train_dataset = ColorizationDataset(
        image_dir=args.train_dir,
        image_size=(args.img_size, args.img_size),
        is_training=True,
        degrade_prob=args.degrade_prob,
        max_samples=args.max_samples if args.max_samples > 0 else None,
        category=category,
    )
    val_dataset = ColorizationDataset(
        image_dir=args.val_dir,
        image_size=(args.img_size, args.img_size),
        is_training=False,
        max_samples=max(50, args.max_samples // 5) if args.max_samples > 0 else None,
        category=category,
    )

    if len(train_dataset) == 0:
        print(f"[ERROR] No training images found in '{args.train_dir}'.")
        return

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    if engine == "resnet_unet":
        model = ResNetUNetColorizer(pretrained_backbone=args.pretrained, use_pretrained_fallback=False).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    elif engine == "pix2pix":
        model = Pix2PixColorizer(use_pretrained_fallback=False).to(device)
        opt_g = torch.optim.Adam(model.generator.parameters(), lr=args.lr, betas=(0.5, 0.999))
        opt_d = torch.optim.Adam(model.discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    elif engine == "transformer":
        model = TransformerColorizer(embed_dim=48, window_size=7, use_pretrained_fallback=False).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    else:
        raise ValueError(f"Unsupported engine '{engine}'. Choose from ['resnet_unet', 'pix2pix', 'transformer'].")

    criterion = ColorizationLoss(l1_weight=args.l1_weight, mse_weight=args.mse_weight)
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        if engine == "pix2pix":
            g_loss, d_loss = train_pix2pix_epoch(
                model, train_loader, opt_g, opt_d, device, epoch, args.epochs, lambda_l1=args.lambda_l1
            )
            train_metric_str = f"G_Loss: {g_loss:.4f} | D_Loss: {d_loss:.4f}"
        else:
            train_loss = train_regression_epoch(model, train_loader, criterion, optimizer, device, epoch, args.epochs)
            scheduler.step()
            train_metric_str = f"Train Loss: {train_loss:.4f}"

        val_loss, val_psnr, val_ssim = validate(model, val_loader, criterion, device)
        elapsed = time.time() - start_time

        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] {train_metric_str} | "
            f"Val Loss: {val_loss:.4f} | PSNR: {val_psnr:.2f}dB | SSIM: {val_ssim:.4f} | Time: {elapsed:.1f}s"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            ckpt_filename = f"{engine}_best.pth" if category == "general" else f"{engine}_{category}_best.pth"
            best_path = os.path.join(args.checkpoint_dir, ckpt_filename)
            torch.save(
                {
                    "epoch": epoch,
                    "arch": engine,
                    "category": category,
                    "model_state_dict": model.state_dict(),
                    "val_loss": val_loss,
                    "val_psnr": val_psnr,
                    "val_ssim": val_ssim,
                },
                best_path,
            )
            print(f"  >>> Best checkpoint saved to: {best_path}")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"[EARLY STOPPING] Validation loss stopped improving for {args.patience} epochs.")
                break

    print("[SUCCESS] Training pipeline completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WarnaIn v3 Multi-Paradigm Training Script")
    parser.add_argument(
        "--engine",
        type=str,
        default="resnet_unet",
        choices=["resnet_unet", "pix2pix", "transformer"],
        help="Paradigm architecture to train",
    )
    parser.add_argument("--train_dir", type=str, default="data/splits/train")
    parser.add_argument("--val_dir", type=str, default="data/splits/val")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--category", type=str, default="general", choices=list(VALID_CATEGORIES))
    parser.add_argument("--pretrained", action="store_true", default=True)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--l1_weight", type=float, default=0.7)
    parser.add_argument("--mse_weight", type=float, default=0.3)
    parser.add_argument("--lambda_l1", type=float, default=100.0)
    parser.add_argument("--degrade_prob", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max_samples", type=int, default=0, help="Limit dataset size (0 for all)")

    args = parser.parse_args()
    run_training(args)
