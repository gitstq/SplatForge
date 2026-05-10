"""Utility functions for SplatForge."""

import numpy as np
import time
import logging
from typing import Optional

logger = logging.getLogger(__name__)


def format_number(n: int) -> str:
    """Format large numbers with K/M/B suffixes."""
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.1f}B"
    elif n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    elif n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def format_bytes(size: int) -> str:
    """Format byte sizes with human-readable units."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size < 1024:
            return f"{size:.1f}{unit}"
        size /= 1024
    return f"{size:.1f}TB"


def estimate_memory(num_splats: int, has_sh: bool = False) -> dict:
    """
    Estimate memory usage for a point cloud.

    Args:
        num_splats: Number of splats
        has_sh: Whether spherical harmonics are included

    Returns:
        Dictionary with memory estimates per component
    """
    float32_size = 4  # bytes
    base = {
        'positions': num_splats * 3 * float32_size,
        'scales': num_splats * 3 * float32_size,
        'rotations': num_splats * 4 * float32_size,
        'colors': num_splats * 3 * float32_size,
        'alphas': num_splats * 1 * float32_size,
    }
    if has_sh:
        base['sh_coefficients'] = num_splats * 48 * float32_size  # 3x16 SH bands

    base['total'] = sum(base.values())
    return base


class Timer:
    """Simple context manager for timing operations."""

    def __init__(self, name: str = "Operation"):
        self.name = name
        self.start_time = 0.0
        self.elapsed = 0.0

    def __enter__(self):
        self.start_time = time.time()
        logger.info(f"[Timer] {self.name} started...")
        return self

    def __exit__(self, *args):
        self.elapsed = time.time() - self.start_time
        logger.info(f"[Timer] {self.name} completed in {self.elapsed:.2f}s")


def create_sample_cloud(num_splats: int = 1000,
                        shape: str = 'sphere',
                        radius: float = 5.0,
                        seed: Optional[int] = None) -> 'SplatData':
    """
    Generate a sample point cloud for testing and demonstration.

    Args:
        num_splats: Number of splats to generate
        shape: Shape type ('sphere', 'cube', 'plane', 'random')
        radius: Size parameter for the shape
        seed: Random seed

    Returns:
        Generated SplatData
    """
    from splatforge.core.structures import SplatData

    rng = np.random.RandomState(seed)

    if shape == 'sphere':
        # Uniform points on sphere surface with some noise
        phi = rng.uniform(0, 2 * np.pi, num_splats)
        cos_theta = rng.uniform(-1, 1, num_splats)
        sin_theta = np.sqrt(1 - cos_theta ** 2)
        r = radius * (0.8 + 0.2 * rng.random(num_splats))
        positions = np.column_stack([
            r * sin_theta * np.cos(phi),
            r * sin_theta * np.sin(phi),
            r * cos_theta,
        ]).astype(np.float32)
    elif shape == 'cube':
        positions = (rng.random((num_splats, 3)) * 2 - 1) * radius
        positions = positions.astype(np.float32)
    elif shape == 'plane':
        x = (rng.random(num_splats) * 2 - 1) * radius
        y = (rng.random(num_splats) * 2 - 1) * radius
        z = rng.normal(0, 0.05, num_splats)
        positions = np.column_stack([x, y, z]).astype(np.float32)
    elif shape == 'random':
        positions = rng.randn(num_splats, 3) * radius
        positions = positions.astype(np.float32)
    else:
        raise ValueError(f"Unknown shape: {shape}")

    # Generate colors based on position (gradient)
    normalized = (positions - positions.min(axis=0)) / (positions.max(axis=0) - positions.min(axis=0) + 1e-8)
    colors = normalized.astype(np.float32)

    # Random scales
    scales = rng.uniform(0.005, 0.05, (num_splats, 3)).astype(np.float32)

    # Random rotations (unit quaternions)
    rotations = rng.randn(num_splats, 4).astype(np.float32)
    norms = np.linalg.norm(rotations, axis=1, keepdims=True)
    rotations = rotations / np.maximum(norms, 1e-8)

    # Random alphas
    alphas = rng.uniform(0.5, 1.0, (num_splats, 1)).astype(np.float32)

    data = SplatData(
        positions=positions,
        scales=scales,
        rotations=rotations,
        colors=colors,
        alphas=alphas,
        description=f"Sample {shape} ({num_splats} splats)",
    )

    logger.info(f"Generated sample {shape} with {num_splats} splats")
    return data
