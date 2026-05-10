"""
Core data structures for 3D Gaussian Splat point cloud representation.

This module defines the SplatData class, which is the central data structure
for storing and manipulating 3D Gaussian Splat point cloud data.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple, List
import struct
import io


@dataclass
class SplatData:
    """
    Core data structure for 3D Gaussian Splat point cloud data.

    Each Gaussian splat is defined by:
    - Position (x, y, z): 3D coordinates in world space
    - Scale (sx, sy, sz): Per-axis scale factors
    - Rotation (qw, qx, qy, qz): Quaternion rotation
    - Color (r, g, b): RGB color values [0, 1]
    - Alpha: Opacity/transparency value [0, 1]
    - SH coefficients: Spherical harmonics for view-dependent color (optional)
    """

    # Core attributes - stored as numpy arrays for vectorized operations
    positions: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    scales: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    rotations: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), dtype=np.float32))
    colors: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    alphas: np.ndarray = field(default_factory=lambda: np.zeros((0, 1), dtype=np.float32))
    sh_coefficients: Optional[np.ndarray] = None

    # Metadata
    source_file: str = ""
    description: str = ""

    @property
    def num_splats(self) -> int:
        """Return the number of splats in the point cloud."""
        return len(self.positions)

    @property
    def is_empty(self) -> bool:
        """Check if the point cloud has no splats."""
        return self.num_splats == 0

    @property
    def bounding_box(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate the axis-aligned bounding box of the point cloud.

        Returns:
            Tuple of (min_coords, max_coords) each of shape (3,)
        """
        if self.is_empty:
            return np.zeros(3), np.zeros(3)
        return self.positions.min(axis=0), self.positions.max(axis=0)

    @property
    def center(self) -> np.ndarray:
        """Calculate the center point of the bounding box."""
        if self.is_empty:
            return np.zeros(3)
        bb_min, bb_max = self.bounding_box
        return (bb_min + bb_max) / 2.0

    @property
    def extent(self) -> np.ndarray:
        """Calculate the extent (size) of the bounding box."""
        if self.is_empty:
            return np.zeros(3)
        bb_min, bb_max = self.bounding_box
        return bb_max - bb_min

    def get_statistics(self) -> dict:
        """
        Compute comprehensive statistics about the point cloud.

        Returns:
            Dictionary containing statistical metrics
        """
        if self.is_empty:
            return {"num_splats": 0}

        stats = {
            "num_splats": self.num_splats,
            "bounding_box_min": self.bounding_box[0].tolist(),
            "bounding_box_max": self.bounding_box[1].tolist(),
            "center": self.center.tolist(),
            "extent": self.extent.tolist(),
            "position_mean": self.positions.mean(axis=0).tolist(),
            "position_std": self.positions.std(axis=0).tolist(),
            "scale_mean": self.scales.mean(axis=0).tolist() if len(self.scales) > 0 else [0, 0, 0],
            "scale_min": self.scales.min(axis=0).tolist() if len(self.scales) > 0 else [0, 0, 0],
            "scale_max": self.scales.max(axis=0).tolist() if len(self.scales) > 0 else [0, 0, 0],
            "alpha_mean": float(self.alphas.mean()) if len(self.alphas) > 0 else 0.0,
            "alpha_min": float(self.alphas.min()) if len(self.alphas) > 0 else 0.0,
            "alpha_max": float(self.alphas.max()) if len(self.alphas) > 0 else 0.0,
            "color_mean": self.colors.mean(axis=0).tolist() if len(self.colors) > 0 else [0, 0, 0],
            "has_sh_coefficients": self.sh_coefficients is not None,
        }

        # Compute scale distribution histogram
        if len(self.scales) > 0:
            avg_scales = self.scales.mean(axis=1)
            stats["scale_distribution"] = {
                "percentile_25": float(np.percentile(avg_scales, 25)),
                "percentile_50": float(np.percentile(avg_scales, 50)),
                "percentile_75": float(np.percentile(avg_scales, 75)),
                "percentile_95": float(np.percentile(avg_scales, 95)),
                "percentile_99": float(np.percentile(avg_scales, 99)),
            }

        return stats

    def validate(self) -> Tuple[bool, List[str]]:
        """
        Validate the integrity of the point cloud data.

        Returns:
            Tuple of (is_valid, list_of_issues)
        """
        issues = []

        # Check array lengths consistency
        n = self.num_splats
        if n == 0:
            return True, []

        if len(self.scales) != n:
            issues.append(f"Scale count ({len(self.scales)}) != position count ({n})")
        if len(self.rotations) != n:
            issues.append(f"Rotation count ({len(self.rotations)}) != position count ({n})")
        if len(self.colors) != n:
            issues.append(f"Color count ({len(self.colors)}) != position count ({n})")
        if len(self.alphas) != n:
            issues.append(f"Alpha count ({len(self.alphas)}) != position count ({n})")

        # Check for NaN/Inf values
        for name, arr in [("positions", self.positions), ("scales", self.scales),
                          ("rotations", self.rotations), ("colors", self.colors)]:
            if np.isnan(arr).any():
                issues.append(f"{name} contains NaN values")
            if np.isinf(arr).any():
                issues.append(f"{name} contains Inf values")

        # Check alpha range
        if self.alphas.min() < 0 or self.alphas.max() > 1:
            issues.append(f"Alpha values out of range [0,1]: min={self.alphas.min()}, max={self.alphas.max()}")

        # Check color range
        if self.colors.min() < 0 or self.colors.max() > 1:
            issues.append(f"Color values out of range [0,1]: min={self.colors.min()}, max={self.colors.max()}")

        # Check scale positivity
        if (self.scales < 0).any():
            issues.append("Scale values contain negative numbers")

        # Check quaternion normalization
        if len(self.rotations) > 0:
            norms = np.linalg.norm(self.rotations, axis=1)
            if not np.allclose(norms, 1.0, atol=0.1):
                issues.append(f"Rotation quaternions not normalized: mean norm={norms.mean():.4f}")

        return len(issues) == 0, issues

    def normalize_quaternions(self):
        """Normalize all rotation quaternions to unit length."""
        if len(self.rotations) > 0:
            norms = np.linalg.norm(self.rotations, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-8)  # Avoid division by zero
            self.rotations = self.rotations / norms

    def clamp_values(self):
        """Clamp alpha and color values to valid ranges."""
        self.alphas = np.clip(self.alphas, 0.0, 1.0)
        self.colors = np.clip(self.colors, 0.0, 1.0)
        self.scales = np.maximum(self.scales, 1e-6)

    def copy(self) -> 'SplatData':
        """Create a deep copy of this SplatData."""
        return SplatData(
            positions=self.positions.copy(),
            scales=self.scales.copy(),
            rotations=self.rotations.copy(),
            colors=self.colors.copy(),
            alphas=self.alphas.copy(),
            sh_coefficients=self.sh_coefficients.copy() if self.sh_coefficients is not None else None,
            source_file=self.source_file,
            description=self.description,
        )

    def __repr__(self) -> str:
        return (f"SplatData(num_splats={self.num_splats}, "
                f"bbox={self.bounding_box[0].tolist()}~{self.bounding_box[1].tolist()})")
