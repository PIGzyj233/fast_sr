"""
Core models and losses for QuickSRNet-Medium 1.5x two-stage training:
  - QuickSRNetMedium15x: exact topology match to Qualcomm AIMET Model Zoo quicksrnet_medium_1.5x
  - CharbonnierLoss: smooth pixel loss for Stage 1
  - VGG19PerceptualLoss: multi-scale VGG19 perceptual loss (Stage 2 training-only)
  - UNetDiscriminatorSN: Spectral-Normalized U-Net discriminator (Stage 2 training-only)
  - USMSharpener: gentle thresholded unsharp mask for crisp game UI/text edges
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from torchvision.models import VGG19_Weights, vgg19


class QuickSRNetMedium15x(nn.Module):
    """
    Exact match to AIMET Model Zoo QuickSRNetMedium(scaling_factor=1.5):
      - 6 conv layers (3->32, 5x 32->32), each 3x3 pad=1 + Hardtanh(0, 1)
      - PixelUnshuffle(2)  [32 -> 128 channels, H/2 x W/2]
      - conv_last: 1x1 Conv (128 -> 27) + Hardtanh(0, 1)
      - PixelShuffle(3)    [27 -> 3 channels, 1.5H x 1.5W]
      - No input-to-output residual connection (use_ito_connection=False)
      - Input strictly in [0, 1], H and W must be even integers.
    """

    def __init__(
        self,
        num_channels: int = 32,
        num_intermediate_layers: int = 5,
        in_channels: int = 3,
        out_channels: int = 3,
    ):
        super().__init__()
        self.scaling_factor = 1.5
        self.out_channels = out_channels

        intermediate_layers = []
        for _ in range(num_intermediate_layers):
            intermediate_layers.extend([
                nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1),
                nn.Hardtanh(min_val=0.0, max_val=1.0),
            ])

        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, num_channels, kernel_size=3, padding=1),
            nn.Hardtanh(min_val=0.0, max_val=1.0),
            *intermediate_layers,
        )
        self.space_to_depth = nn.PixelUnshuffle(2)
        self.conv_last = nn.Conv2d(num_channels * 4, out_channels * 9, kernel_size=1, padding=0)
        self.clip_output = nn.Hardtanh(min_val=0.0, max_val=1.0)
        self.depth_to_space = nn.PixelShuffle(3)
        self._init_partial_identity()

    def _init_partial_identity(self):
        for layer in self.cnn:
            if isinstance(layer, nn.Conv2d):
                mid = layer.kernel_size[0] // 2
                n_res = min(layer.in_channels, layer.out_channels)
                with torch.no_grad():
                    for idx in range(n_res):
                        layer.weight[idx, idx, mid, mid] += 1.0
        mid = self.conv_last.kernel_size[0] // 2
        out_ch = self.conv_last.out_channels
        s2 = out_ch // self.out_channels
        with torch.no_grad():
            for idx_out in range(out_ch):
                idx_in = idx_out // s2
                self.conv_last.weight[idx_out, idx_in, mid, mid] += 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cnn(x)
        x = self.space_to_depth(x)
        x = self.conv_last(x)
        x = self.clip_output(x)
        return self.depth_to_space(x)


def load_aimet_pretrained(model: QuickSRNetMedium15x, ckpt_path: str) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model.load_state_dict(sd, strict=True)
    return ckpt if isinstance(ckpt, dict) else {}


class CharbonnierLoss(nn.Module):
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps2 = eps * eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        return torch.mean(torch.sqrt(diff * diff + self.eps2))


class USMSharpener(nn.Module):
    """Gentle thresholded unsharp mask on [0, 1] RGB tensors for crisp game UI/edges."""

    def __init__(self, kernel_size: int = 15, sigma: float = 1.5, weight: float = 0.35, threshold: float = 10.0 / 255.0):
        super().__init__()
        self.weight = weight
        self.threshold = threshold
        self.pad = kernel_size // 2
        coords = torch.arange(kernel_size, dtype=torch.float32) - self.pad
        g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
        g = g / g.sum()
        kernel = torch.outer(g, g).view(1, 1, kernel_size, kernel_size).repeat(3, 1, 1, 1)
        self.register_buffer("kernel", kernel)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight <= 0:
            return x
        blur = F.conv2d(F.pad(x, (self.pad, self.pad, self.pad, self.pad), mode="reflect"), self.kernel, groups=3)
        residual = x - blur
        mask = (residual.abs() > self.threshold).float()
        soft_mask = F.conv2d(F.pad(mask, (self.pad, self.pad, self.pad, self.pad), mode="reflect"), self.kernel, groups=3)
        sharp = torch.clamp(x + self.weight * residual, 0.0, 1.0)
        return soft_mask * sharp + (1.0 - soft_mask) * x


class VGG19PerceptualLoss(nn.Module):
    """
    Real-ESRGAN multi-layer VGG19 perceptual loss (pre-activation conv1_2, conv2_2, conv3_4, conv4_4, conv5_4).
    Input expected in [0, 1] RGB. Training-only, frozen.
    """

    def __init__(self):
        super().__init__()
        feats = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features
        # Layer indices in torchvision vgg19.features (pre-ReLU conv outputs):
        # conv1_2=2, conv2_2=7, conv3_4=16, conv4_4=25, conv5_4=34
        self.layer_weights = {2: 0.1, 7: 0.1, 16: 1.0, 25: 1.0, 34: 1.0}
        self.max_idx = max(self.layer_weights.keys())
        self.vgg = nn.Sequential(*list(feats.children())[: self.max_idx + 1]).eval()
        for p in self.vgg.parameters():
            p.requires_grad = False
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _extract(self, x: torch.Tensor) -> dict[int, torch.Tensor]:
        x = (x - self.mean) / self.std
        out = {}
        for i, layer in enumerate(self.vgg):
            x = layer(x)
            if i in self.layer_weights:
                out[i] = x
        return out

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_f = self._extract(pred)
        with torch.no_grad():
            tgt_f = self._extract(target)
        loss = 0.0
        for idx, w in self.layer_weights.items():
            loss = loss + w * F.l1_loss(pred_f[idx], tgt_f[idx])
        return loss


class UNetDiscriminatorSN(nn.Module):
    """
    Real-ESRGAN Spectral-Normalized U-Net Discriminator (training-only).
    Produces pixel-level real/fake logits at input resolution (supports 288x288 cleanly since 288 % 8 == 0).
    """

    def __init__(self, in_channels: int = 3, num_feat: int = 64):
        super().__init__()
        self.conv0 = nn.Conv2d(in_channels, num_feat, 3, 1, 1)

        self.conv1 = spectral_norm(nn.Conv2d(num_feat, num_feat * 2, 4, 2, 1, bias=False))
        self.conv2 = spectral_norm(nn.Conv2d(num_feat * 2, num_feat * 4, 4, 2, 1, bias=False))
        self.conv3 = spectral_norm(nn.Conv2d(num_feat * 4, num_feat * 8, 4, 2, 1, bias=False))

        self.conv4 = spectral_norm(nn.Conv2d(num_feat * 8, num_feat * 4, 3, 1, 1, bias=False))
        self.conv5 = spectral_norm(nn.Conv2d(num_feat * 4, num_feat * 2, 3, 1, 1, bias=False))
        self.conv6 = spectral_norm(nn.Conv2d(num_feat * 2, num_feat, 3, 1, 1, bias=False))

        self.conv7 = spectral_norm(nn.Conv2d(num_feat, num_feat, 3, 1, 1, bias=False))
        self.conv8 = spectral_norm(nn.Conv2d(num_feat, num_feat, 3, 1, 1, bias=False))
        self.conv9 = nn.Conv2d(num_feat, 1, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = F.leaky_relu(self.conv0(x), 0.2, inplace=True)
        x1 = F.leaky_relu(self.conv1(x0), 0.2, inplace=True)
        x2 = F.leaky_relu(self.conv2(x1), 0.2, inplace=True)
        x3 = F.leaky_relu(self.conv3(x2), 0.2, inplace=True)

        x3 = F.interpolate(x3, scale_factor=2, mode="bilinear", align_corners=False)
        x4 = F.leaky_relu(self.conv4(x3), 0.2, inplace=True) + x2

        x4 = F.interpolate(x4, scale_factor=2, mode="bilinear", align_corners=False)
        x5 = F.leaky_relu(self.conv5(x4), 0.2, inplace=True) + x1

        x5 = F.interpolate(x5, scale_factor=2, mode="bilinear", align_corners=False)
        x6 = F.leaky_relu(self.conv6(x5), 0.2, inplace=True) + x0

        out = F.leaky_relu(self.conv7(x6), 0.2, inplace=True)
        out = F.leaky_relu(self.conv8(out), 0.2, inplace=True)
        return self.conv9(out)
