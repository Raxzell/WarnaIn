"""
WarnaIn Training Kit — Utility Functions (CIE L*a*b* [-1, 1] Standardized Pipeline).
Matches the evaluation math (PSNR, SSIM, MAE_ab) of the main WarnaIn repository identically,
without any post-prediction category priors or fallback heuristics.
"""

import cv2
import numpy as np
import torch
from PIL import Image
from typing import Optional, Tuple, Union


def rgb_to_lab(rgb_image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Converts an RGB image (uint8 [0, 255]) to normalized float32 CIE Lab channels:
    - L_norm: shape (H, W, 1), float32 in [-1, 1] (mapped from L* in [0, 100])
    - ab_norm: shape (H, W, 2), float32 in [-1, 1] (mapped from a*, b* in [-128, 128])
    """
    if rgb_image.dtype != np.uint8:
        rgb_image = np.clip(rgb_image, 0, 255).astype(np.uint8)

    rgb_float = rgb_image.astype(np.float32) / 255.0
    lab_float = cv2.cvtColor(rgb_float, cv2.COLOR_RGB2Lab)

    L_norm = np.clip((lab_float[:, :, 0:1] / 50.0) - 1.0, -1.0, 1.0).astype(np.float32)
    ab_norm = np.clip(lab_float[:, :, 1:3] / 128.0, -1.0, 1.0).astype(np.float32)
    return L_norm, ab_norm


def lab_to_rgb(L_norm: np.ndarray, ab_norm: np.ndarray, l_range: str = "neg1_1") -> np.ndarray:
    """
    Reconstructs an RGB image (uint8 [0, 255]) from normalized CIE Lab channels.
    """
    if L_norm.ndim == 2:
        L_norm = L_norm[:, :, np.newaxis]

    if l_range == "0_1":
        L_true = np.clip(L_norm.astype(np.float32) * 100.0, 0.0, 100.0)
    else:
        L_true = np.clip((L_norm.astype(np.float32) + 1.0) * 50.0, 0.0, 100.0)

    ab_true = np.clip(ab_norm.astype(np.float32) * 128.0, -127.0, 127.0)

    lab_float = np.concatenate([L_true, ab_true], axis=2).astype(np.float32)
    rgb_float = cv2.cvtColor(lab_float, cv2.COLOR_Lab2RGB)
    return np.clip(np.round(rgb_float * 255.0), 0, 255).astype(np.uint8)


def tensor_to_rgb(L_tensor: torch.Tensor, ab_tensor: torch.Tensor) -> np.ndarray:
    """Converts PyTorch tensors L (1,H,W) or (B,1,H,W) and ab (2,H,W) or (B,2,H,W) to RGB uint8."""
    if L_tensor.ndim == 4:
        L_tensor = L_tensor.squeeze(0)
    if ab_tensor.ndim == 4:
        ab_tensor = ab_tensor.squeeze(0)

    L_np = L_tensor.detach().cpu().numpy().transpose(1, 2, 0)
    ab_np = ab_tensor.detach().cpu().numpy().transpose(1, 2, 0)
    return lab_to_rgb(L_np, ab_np, l_range="neg1_1")


def image_to_tensor(
    image: Union[np.ndarray, Image.Image],
    target_size: Optional[Tuple[int, int]] = (224, 224),
    preserve_aspect: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
    """
    Preprocesses an input RGB image into normalized L* and a*b* PyTorch tensors:
    - L_tensor: (1, 1, H, W) in [-1, 1]
    - ab_tensor: (1, 2, H, W) in [-1, 1]
    - original_size: (orig_W, orig_H)
    """
    if isinstance(image, Image.Image):
        original_size = image.size
        img_np = np.array(image.convert("RGB"))
    else:
        original_size = (image.shape[1], image.shape[0])
        img_np = image.copy()

    if target_size is not None:
        orig_w, orig_h = original_size
        if preserve_aspect and orig_w > 0 and orig_h > 0:
            short_target = min(target_size[0], target_size[1])
            scale = short_target / float(min(orig_w, orig_h))
            new_w = max(32, int(round((orig_w * scale) / 32.0) * 32))
            new_h = max(32, int(round((orig_h * scale) / 32.0) * 32))
            max_dim = short_target * 2
            if new_w > max_dim or new_h > max_dim:
                cap_scale = max_dim / float(max(new_w, new_h))
                new_w = max(32, int(round((new_w * cap_scale) / 32.0) * 32))
                new_h = max(32, int(round((new_h * cap_scale) / 32.0) * 32))
            img_np = cv2.resize(img_np, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            img_np = cv2.resize(img_np, target_size, interpolation=cv2.INTER_AREA)

    L_norm, ab_norm = rgb_to_lab(img_np)
    L_tensor = torch.from_numpy(L_norm.transpose(2, 0, 1)).unsqueeze(0).float()
    ab_tensor = torch.from_numpy(ab_norm.transpose(2, 0, 1)).unsqueeze(0).float()
    return L_tensor, ab_tensor, original_size


def calculate_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    """Calculates Peak Signal-to-Noise Ratio (PSNR) in dB identically to repo src/utils.py."""
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return 100.0
    return float(20.0 * np.log10(255.0 / np.sqrt(mse)))


def calculate_mae(img1: np.ndarray, img2: np.ndarray, on_ab: bool = True) -> float:
    """
    Calculates Mean Absolute Error (MAE).
    If on_ab=True, computes MAE on CIE a*b* chrominance channels in scale [0, 128]
    identically to repo src/utils.py.
    """
    if on_ab and img1.ndim == 3 and img2.ndim == 3:
        _, ab1 = rgb_to_lab(img1)
        _, ab2 = rgb_to_lab(img2)
        return float(np.mean(np.abs(ab1 - ab2)) * 128.0)
    return float(np.mean(np.abs(img1.astype(np.float32) - img2.astype(np.float32))))


def calculate_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """Calculates Structural Similarity Index (SSIM) identically to repo src/utils.py."""
    try:
        from skimage.metrics import structural_similarity as ssim_fn

        if img1.ndim == 3:
            return float(ssim_fn(img1, img2, channel_axis=2, data_range=255))
        return float(ssim_fn(img1, img2, data_range=255))
    except ImportError:
        pass

    if img1.ndim == 3:
        return float(np.mean([_ssim_single_channel(img1[:, :, i], img2[:, :, i]) for i in range(3)]))
    return float(_ssim_single_channel(img1, img2))


def _ssim_single_channel(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    y_true = y_true.astype(np.float64)
    y_pred = y_pred.astype(np.float64)

    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(y_true, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(y_pred, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.filter2D(y_true ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(y_pred ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(y_true * y_pred, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-10
    )
    return float(np.mean(ssim_map))
