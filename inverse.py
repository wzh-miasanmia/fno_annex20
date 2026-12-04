"""Coarse screening and continuous source fitting for arbitrary sensor locations."""

from dataclasses import dataclass
from threading import Lock

import numpy as np
import torch
from torch.nn.functional import grid_sample

from inference import GRID, ROOM, SOURCE_BOUNDS


SCREEN_GRID = (64, 192)
SOURCE_STEP = 0.25


@dataclass(frozen=True)
class Estimate:
    x: float
    y: float
    strength: float
    rmse: float


class ObservationGrid:
    def __init__(self, points):
        scale = np.asarray(ROOM, dtype=np.float32)
        grid = 2 * np.asarray(points, dtype=np.float32) / scale - 1
        self.grid = torch.from_numpy(grid).view(1, 1, -1, 2)

    def sample(self, fields):
        grid = self.grid.expand(len(fields), -1, -1, -1)
        return grid_sample(fields, grid, mode="bilinear", align_corners=True)[:, 0, 0]


class DifferentiableField:
    def __init__(self, predictor, grid):
        self.predictor = predictor
        ny, nx = grid
        row, col = torch.meshgrid(torch.linspace(0, 1, ny), torch.linspace(0, 1, nx), indexing="ij")
        self.coordinates = torch.stack((col, row))
        self.x = col * ROOM[0]
        self.y = row * ROOM[1]

    def __call__(self, sources):
        sx, sy = sources[:, 0, None, None], sources[:, 1, None, None]
        radius = torch.maximum((self.x - sx).abs(), (self.y - sy).abs())
        mask = torch.sigmoid(-self.predictor.slope * (radius - self.predictor.half_source))
        coordinates = self.coordinates.expand(len(sources), -1, -1, -1)
        features = torch.cat((mask[:, None], coordinates), dim=1)
        xm, xs, ym, ys = self.predictor.norms
        normalized = (features - xm) / (xs + 1e-12)
        return self.predictor.model(normalized) * (ys + 1e-12) + ym


def fit_strength(unit_readings, measurements):
    denominator = unit_readings.square().sum(dim=1).clamp_min(torch.finfo(unit_readings.dtype).tiny)
    strength = ((unit_readings * measurements).sum(dim=1) / denominator).clamp_min(0)
    loss = (strength[:, None] * unit_readings - measurements).square().mean(dim=1)
    return strength, loss


def refine(field, sensor_grid, measurements, initial, steps, learning_rate):
    low, high = torch.tensor(SOURCE_BOUNDS).T
    sources = initial.clone().detach().requires_grad_(True)
    optimizer = torch.optim.Adam([sources], lr=learning_rate)
    scale = measurements.square().mean().clamp_min(1e-12)
    best_loss = torch.full((len(initial),), torch.inf)
    best_sources = initial.clone()
    for step in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        _, loss = fit_strength(sensor_grid.sample(field(sources)), measurements)
        with torch.no_grad():
            improved = loss < best_loss
            best_sources[improved] = sources[improved]
            best_loss[improved] = loss[improved]
            if step == steps or best_loss.min() / scale < 1e-9:
                break
        (loss.sum() / scale).backward()
        optimizer.step()
        with torch.no_grad():
            sources.clamp_(low, high)
    return best_sources[best_loss.argsort()]


class SourceLocator:
    def __init__(self, predictor):
        self.coarse = DifferentiableField(predictor, SCREEN_GRID)
        self.fine = DifferentiableField(predictor, GRID)
        x, y = [torch.arange(low, high + SOURCE_STEP / 2, SOURCE_STEP) for low, high in SOURCE_BOUNDS]
        self.candidates = torch.cartesian_prod(x, y)
        self.candidate_fields = None
        self.lock = Lock()

    def locate(self, points, observations):
        grid = ObservationGrid(points)
        amplitude = float(np.max(np.abs(observations)))
        if not np.isfinite(amplitude) or amplitude <= 0:
            raise ValueError("Sensor readings must be finite and include a nonzero signal.")
        measurements = torch.as_tensor(observations / amplitude, dtype=torch.float32)
        with self.lock:
            if self.candidate_fields is None:
                with torch.no_grad():
                    # Generated once from the deployed FNO; these are neither CFD nor stored cases.
                    self.candidate_fields = torch.cat([self.coarse(batch) for batch in self.candidates.split(8)])
            with torch.no_grad():
                _, loss = fit_strength(grid.sample(self.candidate_fields), measurements)
                initial = self.candidates[loss.topk(4, largest=False).indices]
            ranked = refine(self.coarse, grid, measurements, initial, steps=28, learning_rate=.04)
            with torch.no_grad():
                _, full_loss = fit_strength(grid.sample(self.fine(ranked)), measurements)
                best = ranked[full_loss.argmin().view(1)]
            finalist = refine(self.fine, grid, measurements, best, steps=18, learning_rate=.018)
            with torch.no_grad():
                source = finalist[0]
                q, mse = fit_strength(grid.sample(self.fine(source[None])), measurements)
        return Estimate(float(source[0]), float(source[1]), float(q[0]) * amplitude,
                        float(mse[0].sqrt()) * amplitude)


def sample_measurements(field, points):
    return ObservationGrid(points).sample(torch.from_numpy(field)[None, None])[0].numpy()
