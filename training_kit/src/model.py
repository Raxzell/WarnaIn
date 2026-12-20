"""
WarnaIn Training Kit — Multi-Paradigm Deep Learning Colorization Factory.
Implements the 3 architectures identically to repo src/model.py so trained
checkpoints are 100% compatible with build_colorizer() in the main repository.

HARD RULE COMPLIANCE:
- Completely removes _PretrainedCIELabAnchor / _SHARED_ANCHOR / best_model.pth.
- Uses ONLY raw native network outputs during both training and evaluation.
- Supports ResNet-18 ImageNet pretrained encoder weights for ResNetUNetColorizer.
- STRICT checkpoint loading in build_colorizer() (raises error if weights missing).
"""

import os
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. MODEL 1 — CNN / Autoencoder-based: ResNetUNetColorizer
# ==============================================================================
class ResNetBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1, downsample: Optional[nn.Module] = None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)


class ResNet18Encoder(nn.Module):
    """
    ResNet-18 Encoder adapted for 1-channel Luminance L* input in [-1, 1].
    Initializes from ImageNet weights by averaging RGB conv1 filters into 1 channel.
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)

        if pretrained:
            self._load_imagenet_weights()

    def _make_layer(self, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.in_planes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )
        layers = [ResNetBasicBlock(self.in_planes, planes, stride, downsample)]
        self.in_planes = planes
        for _ in range(1, blocks):
            layers.append(ResNetBasicBlock(self.in_planes, planes))
        return nn.Sequential(*layers)

    def _load_imagenet_weights(self):
        state_dict = None
        try:
            from torchvision.models import ResNet18_Weights, resnet18

            state_dict = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).state_dict()
        except Exception:
            try:
                url = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
                state_dict = torch.hub.load_state_dict_from_url(url, map_location="cpu", progress=False)
            except Exception as e:
                print(f"[WARNING] Could not load ImageNet ResNet-18 weights: {e}")

        if state_dict is not None:
            state_dict["conv1.weight"] = state_dict["conv1.weight"].mean(dim=1, keepdim=True)
            state_dict.pop("fc.weight", None)
            state_dict.pop("fc.bias", None)
            self.load_state_dict(state_dict, strict=False)


class TransposedDecoderBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.upconv = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False
        )
        self.bn_up = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.fuse = nn.Sequential(
            nn.Conv2d(out_channels + skip_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn_up(self.upconv(x)))
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.fuse(x)


class ResNetUNetColorizer(nn.Module):
    def __init__(self, pretrained_backbone: bool = True):
        super().__init__()
        self.paradigm = "cnn_resnet_unet"
        self.has_custom_checkpoint = False

        self.encoder = ResNet18Encoder(pretrained=pretrained_backbone)
        self.dec4 = TransposedDecoderBlock(512, 256, 256)
        self.dec3 = TransposedDecoderBlock(256, 128, 128)
        self.dec2 = TransposedDecoderBlock(128, 64, 64)
        self.dec1 = TransposedDecoderBlock(64, 64, 64)
        self.dec0 = TransposedDecoderBlock(64, 1, 32)

        self.head = nn.Sequential(
            nn.Conv2d(32, 2, kernel_size=3, padding=1),
            nn.Tanh(),
        )

    def forward(self, L: torch.Tensor) -> torch.Tensor:
        stem = self.encoder.relu(self.encoder.bn1(self.encoder.conv1(L)))
        feat1 = self.encoder.layer1(self.encoder.maxpool(stem))
        feat2 = self.encoder.layer2(feat1)
        feat3 = self.encoder.layer3(feat2)
        feat4 = self.encoder.layer4(feat3)

        d4 = self.dec4(feat4, feat3)
        d3 = self.dec3(d4, feat2)
        d2 = self.dec2(d3, feat1)
        d1 = self.dec1(d2, stem)
        d0 = self.dec0(d1, L)
        return self.head(d0)


# ==============================================================================
# 2. MODEL 2 — Adversarial / GAN-based: Pix2PixColorizer (cGAN)
# ==============================================================================
class UNetDownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, normalize: bool = True):
        super().__init__()
        layers = [nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=not normalize)]
        if normalize:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetUpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        self.up = nn.Sequential(*layers)
        self.conv_fuse = nn.Sequential(
            nn.Conv2d(out_ch + skip_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv_fuse(x)


class Pix2PixGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.down1 = UNetDownBlock(1, 64, normalize=False)
        self.down2 = UNetDownBlock(64, 128, normalize=True)
        self.down3 = UNetDownBlock(128, 256, normalize=True)
        self.down4 = UNetDownBlock(256, 512, normalize=True)
        self.down5 = UNetDownBlock(512, 512, normalize=True)

        self.bottleneck = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        self.up4 = UNetUpBlock(512, 512, 512, dropout=0.5)
        self.up3 = UNetUpBlock(512, 256, 256, dropout=0.5)
        self.up2 = UNetUpBlock(256, 128, 128, dropout=0.0)
        self.up1 = UNetUpBlock(128, 64, 64, dropout=0.0)

        self.final_up = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 2, kernel_size=3, stride=1, padding=1),
            nn.Tanh(),
        )

    def forward(self, L: torch.Tensor) -> torch.Tensor:
        orig_h, orig_w = L.shape[2], L.shape[3]
        d1 = self.down1(L)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)

        b = self.bottleneck(d5)

        u4 = self.up4(b, d4)
        u3 = self.up3(u4, d3)
        u2 = self.up2(u3, d2)
        u1 = self.up1(u2, d1)
        out = self.final_up(u1)
        if out.shape[2:] != (orig_h, orig_w):
            out = F.interpolate(out, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
        return out


class PatchGANDiscriminator(nn.Module):
    def __init__(self, in_channels: int = 3, ndf: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 4, ndf * 8, kernel_size=4, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 8, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, L: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([L, ab], dim=1))


class Pix2PixColorizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.paradigm = "gan_pix2pix"
        self.has_custom_checkpoint = False
        self.generator = Pix2PixGenerator()
        self.discriminator = PatchGANDiscriminator(in_channels=3)

    def discriminate(self, L: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
        return self.discriminator(L, ab)

    @torch.no_grad()
    def inference(self, L: torch.Tensor) -> torch.Tensor:
        return self.generator(L)

    def forward(self, L: torch.Tensor) -> torch.Tensor:
        return self.generator(L)


# ==============================================================================
# 3. MODEL 3 — Transformer-based: TransformerColorizer (Swin-UNet)
# ==============================================================================
class WindowAttention2D(nn.Module):
    def __init__(self, dim: int, window_size: int = 7, num_heads: int = 4):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

        self.relative_bias = nn.Parameter(
            torch.zeros(num_heads, window_size * window_size, window_size * window_size)
        )
        nn.init.trunc_normal_(self.relative_bias, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        ws = self.window_size

        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h > 0 or pad_w > 0:
            x_pad = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        else:
            x_pad = x

        _, _, Hp, Wp = x_pad.shape
        nH, nW = Hp // ws, Wp // ws

        xw = x_pad.view(B, C, nH, ws, nW, ws).permute(0, 2, 4, 3, 5, 1).contiguous()
        xw = xw.view(B * nH * nW, ws * ws, C)

        B_win, N, _ = xw.shape
        qkv = self.qkv(xw).reshape(B_win, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn + self.relative_bias.unsqueeze(0)
        attn = attn.softmax(dim=-1)

        out = (attn @ v).transpose(1, 2).reshape(B_win, N, C)
        out = self.proj(out)

        out = out.view(B, nH, nW, ws, ws, C).permute(0, 5, 1, 3, 2, 4).contiguous()
        out = out.view(B, C, Hp, Wp)
        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :H, :W]
        return out


class SwinTransformerBlock2D(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, window_size: int = 7, shift_size: int = 0, mlp_ratio: float = 2.0):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.shift_size = shift_size

        self.norm1 = nn.GroupNorm(1, dim)
        self.attn = WindowAttention2D(dim=dim, window_size=window_size, num_heads=num_heads)
        self.norm2 = nn.GroupNorm(1, dim)

        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x_norm = self.norm1(x)
        if self.shift_size > 0:
            shifted_x = torch.roll(x_norm, shifts=(-self.shift_size, -self.shift_size), dims=(2, 3))
            attn_x = self.attn(shifted_x)
            attn_x = torch.roll(attn_x, shifts=(self.shift_size, self.shift_size), dims=(2, 3))
        else:
            attn_x = self.attn(x_norm)

        x = shortcut + attn_x
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerColorizer(nn.Module):
    def __init__(self, embed_dim: int = 48, window_size: int = 7):
        super().__init__()
        self.paradigm = "transformer_swin_unet"
        self.has_custom_checkpoint = False

        self.patch_embed = nn.Sequential(
            nn.Conv2d(1, embed_dim, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=1, padding=1),
        )

        self.enc1 = nn.Sequential(
            SwinTransformerBlock2D(embed_dim, num_heads=4, window_size=window_size, shift_size=0),
            SwinTransformerBlock2D(embed_dim, num_heads=4, window_size=window_size, shift_size=window_size // 2),
        )
        self.down1 = nn.Conv2d(embed_dim, embed_dim * 2, kernel_size=3, stride=2, padding=1)

        self.enc2 = nn.Sequential(
            SwinTransformerBlock2D(embed_dim * 2, num_heads=4, window_size=window_size, shift_size=0),
            SwinTransformerBlock2D(embed_dim * 2, num_heads=4, window_size=window_size, shift_size=window_size // 2),
        )
        self.down2 = nn.Conv2d(embed_dim * 2, embed_dim * 4, kernel_size=3, stride=2, padding=1)

        self.enc3 = nn.Sequential(
            SwinTransformerBlock2D(embed_dim * 4, num_heads=8, window_size=window_size, shift_size=0),
            SwinTransformerBlock2D(embed_dim * 4, num_heads=8, window_size=window_size, shift_size=window_size // 2),
        )
        self.down3 = nn.Conv2d(embed_dim * 4, embed_dim * 8, kernel_size=3, stride=2, padding=1)

        self.bottleneck = nn.Sequential(
            SwinTransformerBlock2D(embed_dim * 8, num_heads=8, window_size=window_size, shift_size=0),
            SwinTransformerBlock2D(embed_dim * 8, num_heads=8, window_size=window_size, shift_size=window_size // 2),
        )

        self.up3 = nn.ConvTranspose2d(embed_dim * 8, embed_dim * 4, kernel_size=2, stride=2)
        self.fuse3 = nn.Conv2d(embed_dim * 8, embed_dim * 4, kernel_size=1)
        self.dec3 = SwinTransformerBlock2D(embed_dim * 4, num_heads=8, window_size=window_size, shift_size=0)

        self.up2 = nn.ConvTranspose2d(embed_dim * 4, embed_dim * 2, kernel_size=2, stride=2)
        self.fuse2 = nn.Conv2d(embed_dim * 4, embed_dim * 2, kernel_size=1)
        self.dec2 = SwinTransformerBlock2D(embed_dim * 2, num_heads=4, window_size=window_size, shift_size=0)

        self.up1 = nn.ConvTranspose2d(embed_dim * 2, embed_dim, kernel_size=2, stride=2)
        self.fuse1 = nn.Conv2d(embed_dim * 2, embed_dim, kernel_size=1)
        self.dec1 = SwinTransformerBlock2D(embed_dim, num_heads=4, window_size=window_size, shift_size=0)

        self.final_expand = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, embed_dim // 2, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(embed_dim // 2 + 1, 2, kernel_size=3, padding=1),
            nn.Tanh(),
        )

    def forward(self, L: torch.Tensor) -> torch.Tensor:
        orig_h, orig_w = L.shape[2], L.shape[3]

        x0 = self.patch_embed(L)
        e1 = self.enc1(x0)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        b = self.bottleneck(self.down3(e3))

        d3 = self.up3(b)
        if d3.shape[2:] != e3.shape[2:]:
            d3 = F.interpolate(d3, size=e3.shape[2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(self.fuse3(torch.cat([d3, e3], dim=1)))

        d2 = self.up2(d3)
        if d2.shape[2:] != e2.shape[2:]:
            d2 = F.interpolate(d2, size=e2.shape[2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(self.fuse2(torch.cat([d2, e2], dim=1)))

        d1 = self.up1(d2)
        if d1.shape[2:] != e1.shape[2:]:
            d1 = F.interpolate(d1, size=e1.shape[2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(self.fuse1(torch.cat([d1, e1], dim=1)))

        up0 = self.final_expand[1](self.final_expand[0](d1))
        if up0.shape[2:] != (orig_h, orig_w):
            up0 = F.interpolate(up0, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
        return self.final_expand[3](self.final_expand[2](torch.cat([up0, L], dim=1)))


# ==============================================================================
# 4. Strict Builder Factory (Training Kit Only)
# ==============================================================================
VALID_ENGINES = ("resnet_unet", "pix2pix", "transformer")


def canonical_engine_key(engine_key: str) -> str:
    key = (engine_key or "resnet_unet").lower().strip()
    if key in ("resnet18", "cnn", "unet", "resnet_unet"):
        return "resnet_unet"
    if key in ("gan", "cgan", "pix2pix"):
        return "pix2pix"
    if key in ("swin", "swin_unet", "restormer", "vit", "transformer"):
        return "transformer"
    raise ValueError(f"Unknown engine_key '{engine_key}'. Choose from {VALID_ENGINES}.")


def build_untrained_colorizer(engine_key: str, pretrained_backbone: bool = True) -> nn.Module:
    key = canonical_engine_key(engine_key)
    if key == "resnet_unet":
        return ResNetUNetColorizer(pretrained_backbone=pretrained_backbone)
    if key == "pix2pix":
        return Pix2PixColorizer()
    return TransformerColorizer(embed_dim=48, window_size=7)


def resolve_kit_checkpoint_path(engine_key: str, ckpt_dir: str, checkpoint_path: Optional[str] = None) -> str:
    if checkpoint_path is not None:
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"STRICT MODE: Checkpoint '{checkpoint_path}' not found.")
        return checkpoint_path

    cand = os.path.join(ckpt_dir, f"{engine_key}_best.pth")
    if not os.path.isfile(cand):
        raise FileNotFoundError(
            f"STRICT MODE: Checkpoint '{cand}' tidak ditemukan untuk '{engine_key}'. "
            "Training kit melarang fallback ke anchor/best_model.pth. "
            "Jalankan training terlebih dahulu atau arahkan --ckpt_dir ke folder checkpoint hasil training."
        )
    return cand


def build_colorizer_strict(
    engine_key: str,
    ckpt_dir: str = "outputs/checkpoints_new",
    checkpoint_path: Optional[str] = None,
    device: str = "cpu",
) -> nn.Module:
    """
    Loads one of the 3 paradigms STRICTLY from trained checkpoints inside training_kit.
    Raises FileNotFoundError / RuntimeError if weights are missing or incompatible.
    """
    key = canonical_engine_key(engine_key)
    torch_device = torch.device("cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu")

    resolved_ckpt = resolve_kit_checkpoint_path(key, ckpt_dir=ckpt_dir, checkpoint_path=checkpoint_path)
    model = build_untrained_colorizer(key, pretrained_backbone=False)

    ckpt = torch.load(resolved_ckpt, map_location=torch_device)
    state_dict: Dict[str, torch.Tensor] = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    if not isinstance(state_dict, dict):
        raise RuntimeError(f"STRICT MODE: Invalid checkpoint structure in '{resolved_ckpt}'.")

    # Normalize bare generator state_dict if ever supplied directly, without altering strictness
    if key == "pix2pix" and any(k.startswith("down1.") for k in state_dict.keys()):
        state_dict = {f"generator.{k}": v for k, v in state_dict.items()}

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if key == "pix2pix":
        bad_missing = [k for k in missing if not k.startswith("discriminator.")]
    else:
        bad_missing = list(missing)

    if bad_missing or unexpected:
        raise RuntimeError(
            f"STRICT MODE: Incompatible checkpoint keys for '{key}' in '{resolved_ckpt}'. "
            f"Missing critical keys={len(bad_missing)}, unexpected={len(unexpected)}."
        )

    model.has_custom_checkpoint = True
    model.to(torch_device)
    model.eval()
    return model
