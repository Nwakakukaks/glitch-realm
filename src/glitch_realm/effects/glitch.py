import math
from typing import Any

import torch
import torch.nn.functional as F


def _as_str(x: Any) -> str:
    if isinstance(x, str):
        return x
    if hasattr(x, "value"):
        return str(x.value)
    return str(x)


def _screen_blend(base: torch.Tensor, overlay: torch.Tensor) -> torch.Tensor:
    return 1.0 - (1.0 - base) * (1.0 - overlay)


def glitch_realm_effect(
    frames: torch.Tensor,
    *,
    pixel_shift: float = 0.55,
    color_distort: float = 0.45,
    scanlines: float = 0.55,
    noise_level: float = 0.28,
    shockwave: float = 0.35,
    time: float = 0.0,
) -> torch.Tensor:
    """High-energy club glitch: RGB split, scanline pulse, grain, and shock rings."""
    if frames.ndim != 4:
        raise ValueError("glitch_realm_effect expects THWC frames")

    t, h, w, _ = frames.shape
    device = frames.device
    result = frames.clone()

    # 1) Rhythmic horizontal tearing bands
    if pixel_shift > 0.0:
        yy = torch.linspace(0.0, 1.0, h, device=device).view(1, h, 1)
        phase = time * (3.5 + 4.0 * pixel_shift)
        band_wave = torch.sin((yy * 22.0 + phase) * math.pi)
        band_gate = (band_wave > (0.55 - 0.45 * pixel_shift)).float()
        max_px = max(1, int((6 + 64 * pixel_shift)))
        offsets = (band_wave * max_px).to(torch.int64)

        for i in range(t):
            shifted = torch.roll(result[i], shifts=int(offsets[0, :, 0].mean().item()), dims=1)
            gate = band_gate[0].unsqueeze(-1)
            result[i] = shifted * gate + result[i] * (1.0 - gate)

    # 2) RGB channel split (chromatic abrasion)
    if color_distort > 0.0:
        rx = int((2 + 26 * color_distort) * math.sin(time * 2.2))
        gx = int((1 + 18 * color_distort) * math.cos(time * 1.7 + 1.1))
        bx = -int((2 + 30 * color_distort) * math.sin(time * 1.3 + 0.8))

        r = torch.roll(result[..., 0], shifts=rx, dims=2)
        g = torch.roll(result[..., 1], shifts=gx, dims=2)
        b = torch.roll(result[..., 2], shifts=bx, dims=2)
        split = torch.stack([r, g, b], dim=-1)
        result = result * (1.0 - color_distort * 0.75) + split * (color_distort * 0.75)

    # 3) Scanline + shadow-mask simulation
    if scanlines > 0.0:
        y = torch.arange(h, device=device, dtype=torch.float32).view(1, h, 1, 1)
        x = torch.arange(w, device=device, dtype=torch.float32).view(1, 1, w, 1)
        line = 0.85 + 0.15 * torch.sin((y * 0.9 + time * 40.0) * math.pi)
        triad = 0.92 + 0.08 * torch.sin((x * 0.33 + time * 6.0) * math.pi)
        crt = (line * triad).expand(t, h, w, 1)
        result = result * (1.0 - scanlines * 0.55) + result * crt * (scanlines * 0.55)

    # 4) Grain + digital noise
    if noise_level > 0.0:
        grain = torch.rand_like(result)
        luma = result.mean(dim=-1, keepdim=True)
        grain = (grain - 0.5) * (0.10 + 0.45 * (1.0 - luma))
        result = result + grain * noise_level

    # 5) Shockwave ring distortion (vectorized grid sampling)
    if shockwave > 0.0:
        yy = torch.linspace(-1.0, 1.0, h, device=device)
        xx = torch.linspace(-1.0, 1.0, w, device=device)
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        r = torch.sqrt(gx * gx + gy * gy)
        theta_x = gx / (r + 1e-5)
        theta_y = gy / (r + 1e-5)

        ring_center = (time * 0.14) % 1.2
        ring = torch.exp(-((r - ring_center) ** 2) / (0.0015 + 0.010 * shockwave))
        amount = ring * (0.025 + 0.085 * shockwave)

        sample_x = (gx + theta_x * amount).clamp(-1.0, 1.0)
        sample_y = (gy + theta_y * amount).clamp(-1.0, 1.0)
        grid = torch.stack([sample_x, sample_y], dim=-1).unsqueeze(0).expand(t, h, w, 2)

        sampled = F.grid_sample(
            result.permute(0, 3, 1, 2),
            grid,
            mode="bilinear",
            padding_mode="reflection",
            align_corners=True,
        ).permute(0, 2, 3, 1)

        glow = ring.unsqueeze(0).unsqueeze(-1) * torch.tensor([1.0, 0.45, 0.85], device=device).view(1, 1, 1, 3)
        result = sampled * (1.0 - shockwave * 0.7) + _screen_blend(sampled, glow) * (shockwave * 0.7)

    # Club-grade contrast curve
    result = torch.clamp(result, 0.0, 1.0)
    result = torch.pow(result, 0.9)
    return result.clamp(0.0, 1.0)
