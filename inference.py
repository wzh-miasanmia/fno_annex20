"""Inference for the Annex 20 paper's fixed-flow concentration checkpoint."""

import base64
import hashlib
import io
import json
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).resolve().parent
ROOM = (9.0, 3.0)
GRID = (128, 384)
SOURCE_BOUNDS = ((0.5, 7.5), (0.5, 2.5))
MODEL_ID = b"annex20-fixed-c"


class SpectralConv2d(nn.Module):
    def __init__(self, width, modes):
        super().__init__()
        self.modes = modes
        self.weight = nn.Parameter(torch.empty(width, width, *modes, 2))

    def forward(self, x):
        batch, width, ny, nx = x.shape
        fy, fx = self.modes
        source = torch.fft.rfft2(x, norm="ortho")
        out = source.new_zeros(batch, width, ny, nx // 2 + 1)
        out[:, :, :fy, :fx] = torch.einsum(
            "bixy,ioxy->boxy", source[:, :, :fy, :fx], torch.view_as_complex(self.weight)
        )
        return torch.fft.irfft2(out, s=(ny, nx), norm="ortho")


class FixedFNO(nn.Module):
    def __init__(self, width, modes1, modes2, depth):
        super().__init__()
        self.fc0 = nn.Conv2d(3, width, 1)
        self.spec_layers = nn.ModuleList(SpectralConv2d(width, (modes1, modes2)) for _ in range(depth))
        self.w_layers = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(depth))
        self.act = nn.GELU()
        self.fc1 = nn.Conv2d(width, width, 1)
        self.fc2 = nn.Conv2d(width, 1, 1)

    def forward(self, x):
        x = self.fc0(x)
        for spectral, local in zip(self.spec_layers, self.w_layers):
            x = self.act(spectral(x) + local(x))
        return self.fc2(self.act(self.fc1(x)))


def axes():
    return tuple(np.linspace(0, length, n, dtype=np.float32) for length, n in zip(ROOM, GRID[::-1]))


class Predictor:
    def __init__(self, checkpoint):
        self.model = FixedFNO(**checkpoint["architecture"]).eval().requires_grad_(False)
        self.model.load_state_dict(checkpoint["model_state"])
        self.norms = tuple(checkpoint[key] for key in ("x_mean", "x_std", "y_mean", "y_std"))
        self.slope = checkpoint["soft_k"]
        self.half_source = checkpoint["src_size"] / 2
        self.x, self.y = np.meshgrid(*axes())
        ny, nx = GRID
        self.coordinates = np.meshgrid(
            np.linspace(0, 1, nx, dtype=np.float32), np.linspace(0, 1, ny, dtype=np.float32)
        )

    @torch.inference_mode()
    def concentration(self, sx, sy, strength):
        sdf = np.maximum(np.abs(self.x - sx), np.abs(self.y - sy)) - self.half_source
        mask = 1.0 / (1.0 + np.exp(np.clip(self.slope * sdf, -60.0, 60.0)))
        channels = torch.from_numpy(np.stack((mask, *self.coordinates)))[None]
        xm, xs, ym, ys = self.norms
        result = self.model((channels - xm) / (xs + 1e-12)) * (ys + 1e-12) + ym
        field = result[0, 0].numpy() * strength
        if not np.isfinite(field).all():
            raise ValueError("Invalid concentration prediction.")
        return field


def load_predictor(encoded_key):
    torch.set_num_threads(2)
    manifest = json.loads((ROOT / "model_manifest.json").read_text(encoding="utf-8"))
    key = base64.b64decode(encoded_key, validate=True)
    encrypted = (ROOT / manifest["file"]).read_bytes()
    weights = AESGCM(key).decrypt(encrypted[:12], encrypted[12:], MODEL_ID)
    if hashlib.sha256(weights).hexdigest() != manifest["sha256"]:
        raise ValueError("The fixed-flow checkpoint failed its checksum.")
    return Predictor(torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True))
