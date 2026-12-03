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


class RepConv3x3(nn.Module):
    """
    Training-time multi-branch 3x3 block (3x3 Conv + 1x1 Conv + Identity) that collapses
    algebraically into a SINGLE plain 3x3 Conv2d at inference/ONNX export (0 extra latency/DDR).
    Linear in weights, so Stage 3 linear interpolation commutes identically with collapse().
    """

    def __init__(self, channels: int, deploy: bool = False):
        super().__init__()
        self.channels = channels
        self.deploy_mode = deploy
        if deploy:
            self.reparam_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
        else:
            self.conv3x3 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
            self.conv1x1 = nn.Conv2d(channels, channels, kernel_size=1, padding=0, bias=True)
            # Tiny zero-bias init so block starts as exact identity y ≈ x (safe for Hardtanh(0,1))
            nn.init.normal_(self.conv3x3.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.conv3x3.bias)
            nn.init.normal_(self.conv1x1.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.conv1x1.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy_mode:
            return self.reparam_conv(x)
        return self.conv3x3(x) + self.conv1x1(x) + x

    @torch.no_grad()
    def get_fused_params(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.deploy_mode:
            return self.reparam_conv.weight.detach().clone(), self.reparam_conv.bias.detach().clone()
        w = self.conv3x3.weight.detach().clone()
        w[:, :, 1:2, 1:2] += self.conv1x1.weight.detach()
        idx = torch.arange(self.channels, device=w.device)
        w[idx, idx, 1, 1] += 1.0
        b = self.conv3x3.bias.detach() + self.conv1x1.bias.detach()
        return w, b

    @torch.no_grad()
    def collapse(self):
        if self.deploy_mode:
            return self
        w, b = self.get_fused_params()
        fused = nn.Conv2d(self.channels, self.channels, kernel_size=3, padding=1, bias=True).to(
            device=w.device, dtype=w.dtype
        )
        fused.weight.copy_(w)
        fused.bias.copy_(b)
        self.reparam_conv = fused
        del self.conv3x3, self.conv1x1
        self.deploy_mode = True
        return self


class QuickSRNetFolded15x(nn.Module):
    """
    Entry-folded 1.5x real-time mobile SR architecture (zero 6D Transpose in ONNX):
      - conv_entry: Conv2d(3 -> C, k=4, stride=2, pad=1) + Hardtanh(0, 1)  [720xW -> 360x(W/2)]
      - body:       m x (RepConv3x3(C) + Hardtanh(0, 1))                   [runs at 1/4 area!]
      - conv_last:  Conv2d(C -> 27, k=3, stride=1, pad=1) + Hardtanh(0, 1)
      - upscale:    PixelShuffle(3)                                        [360x(W/2) -> 1080x1.5W]

    Presets:
      - C=32, m=5: ~10.2 GMACs @ 720x1280 (~12.8 GMACs @ 720x1600, 1/4 of AIMET Medium -> ~4-6ms Adreno 650)
      - C=48, m=5: ~21.3 GMACs @ 720x1280 (~26.6 GMACs @ 720x1600, sweet spot quality/speed)
    """

    def __init__(
        self,
        num_channels: int = 48,
        num_intermediate_layers: int = 5,
        in_channels: int = 3,
        out_channels: int = 3,
        deploy: bool = False,
    ):
        super().__init__()
        if num_channels < in_channels * 4:
            raise ValueError(f"num_channels ({num_channels}) must be >= {in_channels * 4} for 2x2 RGB identity init.")
        self.scaling_factor = 1.5
        self.num_channels = num_channels
        self.num_intermediate_layers = num_intermediate_layers
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.deploy_mode = deploy

        self.conv_entry = nn.Conv2d(in_channels, num_channels, kernel_size=4, stride=2, padding=1, bias=True)
        self.act_entry = nn.Hardtanh(min_val=0.0, max_val=1.0)

        blocks = []
        for _ in range(num_intermediate_layers):
            blocks.append(RepConv3x3(num_channels, deploy=deploy))
            blocks.append(nn.Hardtanh(min_val=0.0, max_val=1.0))
        self.body = nn.Sequential(*blocks)

        self.conv_last = nn.Conv2d(num_channels, out_channels * 9, kernel_size=3, padding=1, bias=True)
        self.clip_output = nn.Hardtanh(min_val=0.0, max_val=1.0)
        self.depth_to_space = nn.PixelShuffle(3)

        if not deploy:
            self._init_bilinear_identity()

    @torch.no_grad()
    def _init_bilinear_identity(self):
        """
        Initialize conv_entry & conv_last so the untrained network behaves as an exact
        1.5x bilinear upscaler in [0, 1] from step 0 (clean gradient flow through Hardtanh(0,1)).
        """
        nn.init.normal_(self.conv_entry.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.conv_entry.bias)
        # For k=4, s=2, p=1: kernel center (1:3, 1:3) samples the exact 2x2 block (2y+dy, 2x+dx)
        for c_in in range(self.in_channels):
            for dy in range(2):
                for dx in range(2):
                    c_out = c_in * 4 + dy * 2 + dx
                    self.conv_entry.weight[c_out, c_in, 1 + dy, 1 + dx] += 1.0

        nn.init.normal_(self.conv_last.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.conv_last.bias)
        # Map 2x2 RGB pixels (channels 0..11) to 3x3 PixelShuffle(3) CRD channels via bilinear weights
        for c_out_rgb in range(self.out_channels):
            for r in range(3):
                fy = r / 2.0
                for c in range(3):
                    fx = c / 2.0
                    idx_out = c_out_rgb * 9 + r * 3 + c
                    for dy in range(2):
                        wy = (1.0 - fy) if dy == 0 else fy
                        for dx in range(2):
                            wx = (1.0 - fx) if dx == 0 else fx
                            idx_in = c_out_rgb * 4 + dy * 2 + dx
                            self.conv_last.weight[idx_out, idx_in, 1, 1] += wy * wx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act_entry(self.conv_entry(x))
        x = self.body(x)
        x = self.clip_output(self.conv_last(x))
        return self.depth_to_space(x)

    @torch.no_grad()
    def collapse_for_deploy(self) -> "QuickSRNetFolded15x":
        """Return a clean, deployed copy where every RepConv3x3 is fused into a single plain 3x3 Conv2d."""
        deployed = QuickSRNetFolded15x(
            num_channels=self.num_channels,
            num_intermediate_layers=self.num_intermediate_layers,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            deploy=True,
        ).to(device=self.conv_entry.weight.device, dtype=self.conv_entry.weight.dtype)

        deployed.conv_entry.weight.copy_(self.conv_entry.weight)
        deployed.conv_entry.bias.copy_(self.conv_entry.bias)
        for src_m, dst_m in zip(self.body, deployed.body):
            if isinstance(src_m, RepConv3x3):
                w, b = src_m.get_fused_params()
                dst_m.reparam_conv.weight.copy_(w)
                dst_m.reparam_conv.bias.copy_(b)
        deployed.conv_last.weight.copy_(self.conv_last.weight)
        deployed.conv_last.bias.copy_(self.conv_last.bias)
        return deployed.eval()


def build_sr_model(
    arch: str = "folded",
    channels: int = 48,
    num_layers: int = 5,
    deploy: bool = False,
) -> nn.Module:
    if arch == "medium":
        return QuickSRNetMedium15x(num_channels=32, num_intermediate_layers=5)
    if arch == "folded":
        return QuickSRNetFolded15x(num_channels=channels, num_intermediate_layers=num_layers, deploy=deploy)
    raise ValueError(f"Unsupported arch: {arch!r}. Expected 'medium' or 'folded'.")


def load_sr_checkpoint(ckpt_path: str, arch: str | None = None, channels: int = 48, num_layers: int = 5, deploy: bool = False):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ckpt if isinstance(ckpt, dict) else {}
    sd = meta["state_dict"] if "state_dict" in meta else meta
    resolved_arch = arch or meta.get("arch", "medium")
    resolved_ch = meta.get("channels", channels)
    resolved_layers = meta.get("num_layers", num_layers)
    resolved_deploy = meta.get("deploy", deploy)
    model = build_sr_model(resolved_arch, channels=resolved_ch, num_layers=resolved_layers, deploy=resolved_deploy)
    model.load_state_dict(sd, strict=True)
    return model, meta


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
