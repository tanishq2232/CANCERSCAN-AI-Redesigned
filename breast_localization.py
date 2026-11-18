"""Breast ROI segmentation inference for CancerScan-AI.

Architecture matches scripts/breast/train_breast_unet_localization.py:
- grayscale, 512x512 input
- values scaled to [0, 1]
- U-Net with base_channels=16 by default

Research prototype only. The source training run reported test Dice=0.1421,
IoU=0.0857, precision=0.1988 and recall=0.2642; outputs must not be treated
as clinically reliable tumor boundaries or measurements.
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, base: int = 16):
        super().__init__()
        self.enc1 = DoubleConv(1, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.enc4 = DoubleConv(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(base * 8, base * 16)
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.dec4 = DoubleConv(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)
        self.output = nn.Conv2d(base, 1, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.output(d1)


def load_breast_unet(checkpoint_path: Path, device: torch.device):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Breast U-Net checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise RuntimeError("Unexpected U-Net checkpoint format: model_state_dict missing")
    image_size = int(checkpoint.get("image_size", 512))
    base_channels = int(checkpoint.get("base_channels", 16))
    model = UNet(base=base_channels).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, image_size, checkpoint


def predict_breast_roi(
    image: Image.Image,
    model: nn.Module,
    device: torch.device,
    image_size: int = 512,
    threshold: float = 0.5,
    min_component_area: int = 64,
) -> Dict:
    """Return probability map, binary mask, boxes and an overlay at source size."""
    source = image.convert("L")
    original_size = source.size
    resized = source.resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)
    with torch.inference_mode():
        probability = torch.sigmoid(model(tensor))[0, 0].float().cpu().numpy()

    binary = probability >= float(threshold)
    # Connected-component filtering; if OpenCV is unavailable, keep the raw mask.
    boxes: List[Tuple[int, int, int, int]] = []
    try:
        import cv2
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), 8)
        filtered = np.zeros_like(binary, dtype=np.uint8)
        for component_id in range(1, count):
            x, y, w, h, area = stats[component_id]
            if int(area) >= int(min_component_area):
                filtered[labels == component_id] = 1
                boxes.append((int(x), int(y), int(x + w), int(y + h)))
        binary = filtered.astype(bool)
    except ImportError:
        ys, xs = np.where(binary)
        if len(xs):
            boxes.append((int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)))

    mask_small = Image.fromarray((binary * 255).astype(np.uint8)).resize(original_size, Image.Resampling.NEAREST)
    mask_arr = np.asarray(mask_small) > 0
    rgb = np.asarray(image.convert("RGB")).copy()
    # Red overlay only indicates model segmentation, not a verified tumor border.
    tint = np.zeros_like(rgb)
    tint[..., 0] = 255
    rgb[mask_arr] = (0.55 * rgb[mask_arr] + 0.45 * tint[mask_arr]).astype(np.uint8)
    overlay = Image.fromarray(rgb)

    scale_x = original_size[0] / image_size
    scale_y = original_size[1] / image_size
    original_boxes = [
        (round(x * scale_x), round(y * scale_y), round(x2 * scale_x), round(y2 * scale_y))
        for x, y, x2, y2 in boxes
    ]
    return {
        "probability_map": probability,
        "mask": mask_small,
        "overlay": overlay,
        "boxes": original_boxes,
        "threshold": float(threshold),
        "has_region": bool(mask_arr.any()),
        "research_warning": "Experimental ROI segmentation; not a diagnosis or validated tumor measurement.",
    }
