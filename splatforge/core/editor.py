"""
Editing operations for 3D Gaussian Splat point clouds.

Provides tools for:
- Point cloud filtering and selection
- Spatial operations (crop, transform, normalize)
- Attribute manipulation (color, scale, opacity)
- Point cloud splitting and merging
- Quality analysis and repair suggestions
"""

import numpy as np
from typing import Optional, Tuple, List, Callable, Union
from .structures import SplatData
import logging

logger = logging.getLogger(__name__)


class SplatEditor:
    """Collection of editing operations for 3D Gaussian Splat point clouds."""

    # ==================== Selection & Filtering ====================

    @staticmethod
    def filter_by_alpha(data: SplatData, min_alpha: float = 0.0, max_alpha: float = 1.0) -> SplatData:
        """
        Filter splats by opacity/alpha value range.

        Args:
            data: Input SplatData
            min_alpha: Minimum alpha threshold (inclusive)
            max_alpha: Maximum alpha threshold (inclusive)

        Returns:
            Filtered SplatData
        """
        mask = (data.alphas.flatten() >= min_alpha) & (data.alphas.flatten() <= max_alpha)
        return SplatEditor._apply_mask(data, mask, f"alpha [{min_alpha}, {max_alpha}]")

    @staticmethod
    def filter_by_scale(data: SplatData, min_scale: float = 0.0, max_scale: float = float('inf')) -> SplatData:
        """
        Filter splats by average scale value range.

        Args:
            data: Input SplatData
            min_scale: Minimum average scale threshold
            max_scale: Maximum average scale threshold

        Returns:
            Filtered SplatData
        """
        avg_scales = data.scales.mean(axis=1)
        mask = (avg_scales >= min_scale) & (avg_scales <= max_scale)
        return SplatEditor._apply_mask(data, mask, f"scale [{min_scale}, {max_scale}]")

    @staticmethod
    def filter_by_bounding_box(data: SplatData,
                                min_coords: np.ndarray,
                                max_coords: np.ndarray) -> SplatData:
        """
        Filter splats within an axis-aligned bounding box.

        Args:
            data: Input SplatData
            min_coords: Minimum coordinates (x, y, z)
            max_coords: Maximum coordinates (x, y, z)

        Returns:
            Filtered SplatData
        """
        min_coords = np.array(min_coords, dtype=np.float32)
        max_coords = np.array(max_coords, dtype=np.float32)

        mask = np.all((data.positions >= min_coords) & (data.positions <= max_coords), axis=1)
        return SplatEditor._apply_mask(data, mask, "bounding box")

    @staticmethod
    def filter_by_distance(data: SplatData,
                           center: np.ndarray,
                           max_distance: float) -> SplatData:
        """
        Filter splats within a maximum distance from a center point.

        Args:
            data: Input SplatData
            center: Center point (x, y, z)
            max_distance: Maximum distance threshold

        Returns:
            Filtered SplatData
        """
        center = np.array(center, dtype=np.float32)
        distances = np.linalg.norm(data.positions - center, axis=1)
        mask = distances <= max_distance
        return SplatEditor._apply_mask(data, mask, f"distance <= {max_distance}")

    @staticmethod
    def random_subsample(data: SplatData, target_count: int, seed: Optional[int] = None) -> SplatData:
        """
        Randomly subsample the point cloud to a target count.

        Args:
            data: Input SplatData
            target_count: Number of splats to keep
            seed: Random seed for reproducibility

        Returns:
            Subsampled SplatData
        """
        if target_count >= data.num_splats:
            return data.copy()

        rng = np.random.RandomState(seed)
        indices = rng.choice(data.num_splats, size=target_count, replace=False)
        indices.sort()

        result = SplatData(
            positions=data.positions[indices],
            scales=data.scales[indices],
            rotations=data.rotations[indices],
            colors=data.colors[indices],
            alphas=data.alphas[indices],
            sh_coefficients=data.sh_coefficients[indices] if data.sh_coefficients is not None else None,
            source_file=data.source_file,
            description=f"Subsampled ({target_count}/{data.num_splats}) from {data.source_file}",
        )
        logger.info(f"Randomly subsampled from {data.num_splats} to {target_count} splats")
        return result

    # ==================== Spatial Operations ====================

    @staticmethod
    def crop_to_bounding_box(data: SplatData,
                              min_coords: Optional[np.ndarray] = None,
                              max_coords: Optional[np.ndarray] = None,
                              padding: float = 0.0) -> SplatData:
        """
        Crop the point cloud to a bounding box with optional padding.

        Args:
            data: Input SplatData
            min_coords: Minimum coordinates (default: data bbox min)
            max_coords: Maximum coordinates (default: data bbox max)
            padding: Padding around the bounding box

        Returns:
            Cropped SplatData
        """
        bb_min, bb_max = data.bounding_box
        min_coords = np.array(min_coords if min_coords is not None else bb_min, dtype=np.float32) - padding
        max_coords = np.array(max_coords if max_coords is not None else bb_max, dtype=np.float32) + padding

        return SplatEditor.filter_by_bounding_box(data, min_coords, max_coords)

    @staticmethod
    def normalize_position(data: SplatData, mode: str = 'center') -> SplatData:
        """
        Normalize point cloud positions.

        Args:
            data: Input SplatData
            mode: Normalization mode:
                - 'center': Center at origin
                - 'unit': Center and scale to unit bounding box
                - 'sphere': Center and scale to unit sphere

        Returns:
            Normalized SplatData
        """
        result = data.copy()
        center = data.center
        extent = data.extent

        if mode == 'center':
            result.positions -= center
        elif mode == 'unit':
            result.positions = (result.positions - center) / np.maximum(extent.max(), 1e-8)
        elif mode == 'sphere':
            max_dist = np.linalg.norm(data.positions - center, axis=1).max()
            result.positions = (result.positions - center) / max(max_dist, 1e-8)
        else:
            raise ValueError(f"Unknown normalization mode: {mode}")

        logger.info(f"Normalized positions (mode={mode})")
        return result

    @staticmethod
    def transform(data: SplatData,
                  translation: Optional[np.ndarray] = None,
                  rotation_matrix: Optional[np.ndarray] = None,
                  scale: Optional[Union[float, np.ndarray]] = None) -> SplatData:
        """
        Apply affine transformation to the point cloud.

        Args:
            data: Input SplatData
            translation: Translation vector (x, y, z)
            rotation_matrix: 3x3 rotation matrix
            scale: Uniform scale factor or per-axis scale (x, y, z)

        Returns:
            Transformed SplatData
        """
        result = data.copy()

        if translation is not None:
            result.positions += np.array(translation, dtype=np.float32)

        if rotation_matrix is not None:
            rot = np.array(rotation_matrix, dtype=np.float32)
            result.positions = result.positions @ rot.T

        if scale is not None:
            s = np.array(scale, dtype=np.float32)
            result.positions *= s

        logger.info(f"Applied transformation: translate={translation}, rotate={rotation_matrix is not None}, scale={scale}")
        return result

    @staticmethod
    def remove_outliers(data: SplatData,
                        std_threshold: float = 3.0,
                        neighbor_count: int = 10) -> SplatData:
        """
        Remove statistical outliers based on local density.

        Args:
            data: Input SplatData
            std_threshold: Number of standard deviations for outlier threshold
            neighbor_count: Number of nearest neighbors to consider

        Returns:
            SplatData with outliers removed
        """
        if data.num_splats < neighbor_count + 1:
            logger.warning("Not enough points for outlier removal")
            return data.copy()

        # Compute approximate local density using random sampling for large clouds
        n_samples = min(data.num_splats, 5000)
        sample_indices = np.random.choice(data.num_splats, n_samples, replace=False)

        # For each point, compute average distance to k nearest neighbors (approximate)
        mean_dists = np.zeros(data.num_splats, dtype=np.float32)

        for i in range(data.num_splats):
            dists = np.linalg.norm(data.positions[sample_indices] - data.positions[i], axis=1)
            dists.sort()
            mean_dists[i] = dists[:min(neighbor_count, len(dists))].mean()

        # Statistical threshold
        global_mean = mean_dists.mean()
        global_std = mean_dists.std()
        threshold = global_mean + std_threshold * global_std

        mask = mean_dists <= threshold
        result = SplatEditor._apply_mask(data, mask, f"outlier removal (std={std_threshold})")
        logger.info(f"Removed {data.num_splats - result.num_splats} outliers")
        return result

    # ==================== Attribute Operations ====================

    @staticmethod
    def adjust_colors(data: SplatData,
                      brightness: float = 1.0,
                      contrast: float = 1.0,
                      saturation: float = 1.0) -> SplatData:
        """
        Adjust color attributes of the point cloud.

        Args:
            data: Input SplatData
            brightness: Brightness multiplier (1.0 = no change)
            contrast: Contrast multiplier (1.0 = no change)
            saturation: Saturation multiplier (1.0 = no change)

        Returns:
            SplatData with adjusted colors
        """
        result = data.copy()

        # Brightness
        if brightness != 1.0:
            result.colors = result.colors * brightness

        # Contrast
        if contrast != 1.0:
            mean_color = result.colors.mean(axis=0)
            result.colors = (result.colors - mean_color) * contrast + mean_color

        # Saturation
        if saturation != 1.0:
            luminance = 0.299 * result.colors[:, 0] + 0.587 * result.colors[:, 1] + 0.114 * result.colors[:, 2]
            luminance = luminance.reshape(-1, 1)
            result.colors = luminance + (result.colors - luminance) * saturation

        result.colors = np.clip(result.colors, 0.0, 1.0)
        logger.info(f"Adjusted colors: brightness={brightness}, contrast={contrast}, saturation={saturation}")
        return result

    @staticmethod
    def adjust_scales(data: SplatData,
                      multiplier: float = 1.0,
                      min_scale: float = 1e-6,
                      max_scale: float = float('inf')) -> SplatData:
        """
        Adjust scale attributes of the point cloud.

        Args:
            data: Input SplatData
            multiplier: Scale multiplier
            min_scale: Minimum allowed scale
            max_scale: Maximum allowed scale

        Returns:
            SplatData with adjusted scales
        """
        result = data.copy()
        result.scales = result.scales * multiplier
        result.scales = np.clip(result.scales, min_scale, max_scale)
        logger.info(f"Adjusted scales: multiplier={multiplier}")
        return result

    @staticmethod
    def adjust_alphas(data: SplatData,
                      multiplier: float = 1.0,
                      min_alpha: float = 0.0,
                      max_alpha: float = 1.0) -> SplatData:
        """
        Adjust opacity/alpha values of the point cloud.

        Args:
            data: Input SplatData
            multiplier: Alpha multiplier
            min_alpha: Minimum allowed alpha
            max_alpha: Maximum allowed alpha

        Returns:
            SplatData with adjusted alphas
        """
        result = data.copy()
        result.alphas = result.alphas * multiplier
        result.alphas = np.clip(result.alphas, min_alpha, max_alpha)
        logger.info(f"Adjusted alphas: multiplier={multiplier}")
        return result

    @staticmethod
    def set_uniform_color(data: SplatData, color: Tuple[float, float, float]) -> SplatData:
        """
        Set all splats to a uniform color.

        Args:
            data: Input SplatData
            color: RGB color tuple (r, g, b) in [0, 1]

        Returns:
            SplatData with uniform color
        """
        result = data.copy()
        result.colors = np.full_like(result.colors, color, dtype=np.float32)
        logger.info(f"Set uniform color: {color}")
        return result

    @staticmethod
    def set_uniform_scale(data: SplatData, scale: float) -> SplatData:
        """
        Set all splats to a uniform scale.

        Args:
            data: Input SplatData
            scale: Uniform scale value

        Returns:
            SplatData with uniform scale
        """
        result = data.copy()
        result.scales = np.full_like(result.scales, scale, dtype=np.float32)
        logger.info(f"Set uniform scale: {scale}")
        return result

    # ==================== Split & Merge ====================

    @staticmethod
    def split_by_grid(data: SplatData, grid_size: Union[float, Tuple[float, float, float]]) -> List[SplatData]:
        """
        Split the point cloud into a regular grid of sub-clouds.

        Args:
            data: Input SplatData
            grid_size: Size of each grid cell (uniform or per-axis)

        Returns:
            List of SplatData objects for each grid cell
        """
        if isinstance(grid_size, (int, float)):
            grid_size = (grid_size, grid_size, grid_size)

        bb_min = data.bounding_box[0]
        grid_size = np.array(grid_size, dtype=np.float32)

        # Compute grid indices for each point
        grid_indices = np.floor((data.positions - bb_min) / grid_size).astype(int)

        # Group points by grid cell
        from collections import defaultdict
        cells = defaultdict(list)
        for i, idx in enumerate(grid_indices):
            key = tuple(idx)
            cells[key].append(i)

        results = []
        for key, indices in cells.items():
            indices = np.array(indices)
            cell_data = SplatData(
                positions=data.positions[indices],
                scales=data.scales[indices],
                rotations=data.rotations[indices],
                colors=data.colors[indices],
                alphas=data.alphas[indices],
                description=f"Grid cell {key}",
            )
            results.append(cell_data)

        logger.info(f"Split into {len(results)} grid cells")
        return results

    @staticmethod
    def merge(datas: List[SplatData]) -> SplatData:
        """
        Merge multiple SplatData objects into one.

        Args:
            datas: List of SplatData objects to merge

        Returns:
            Merged SplatData
        """
        if not datas:
            return SplatData()

        all_positions = []
        all_scales = []
        all_rotations = []
        all_colors = []
        all_alphas = []

        for d in datas:
            if d.is_empty:
                continue
            all_positions.append(d.positions)
            all_scales.append(d.scales)
            all_rotations.append(d.rotations)
            all_colors.append(d.colors)
            all_alphas.append(d.alphas)

        if not all_positions:
            return SplatData()

        merged = SplatData(
            positions=np.concatenate(all_positions, axis=0),
            scales=np.concatenate(all_scales, axis=0),
            rotations=np.concatenate(all_rotations, axis=0),
            colors=np.concatenate(all_colors, axis=0),
            alphas=np.concatenate(all_alphas, axis=0),
            description=f"Merged from {len(datas)} sources",
        )

        logger.info(f"Merged {len(datas)} point clouds into {merged.num_splats} splats")
        return merged

    # ==================== Quality Analysis ====================

    @staticmethod
    def analyze_quality(data: SplatData) -> dict:
        """
        Perform comprehensive quality analysis on the point cloud.

        Args:
            data: Input SplatData

        Returns:
            Dictionary with quality metrics and suggestions
        """
        issues = []
        warnings = []
        score = 100.0

        # Check data integrity
        is_valid, validation_issues = data.validate()
        if not is_valid:
            for issue in validation_issues:
                issues.append(f"Data integrity: {issue}")
                score -= 10

        if data.is_empty:
            issues.append("Point cloud is empty")
            return {"score": 0, "issues": issues, "warnings": warnings, "suggestions": []}

        # Check for very small/zero scales
        tiny_scales = (data.scales < 1e-5).any(axis=1).sum()
        if tiny_scales > 0:
            pct = tiny_scales / data.num_splats * 100
            if pct > 5:
                issues.append(f"{tiny_scales} splats ({pct:.1f}%) have very small scales (<1e-5)")
                score -= 5
            else:
                warnings.append(f"{tiny_scales} splats ({pct:.1f}%) have very small scales")

        # Check for very large scales
        huge_scales = (data.scales > 1.0).any(axis=1).sum()
        if huge_scales > 0:
            pct = huge_scales / data.num_splats * 100
            if pct > 5:
                issues.append(f"{huge_scales} splats ({pct:.1f}%) have very large scales (>1.0)")
                score -= 5
            else:
                warnings.append(f"{huge_scales} splats ({pct:.1f}%) have very large scales")

        # Check for near-zero opacity
        transparent = (data.alphas.flatten() < 0.01).sum()
        if transparent > 0:
            pct = transparent / data.num_splats * 100
            if pct > 10:
                warnings.append(f"{transparent} splats ({pct:.1f}%) are nearly transparent (alpha < 0.01)")
                score -= 3

        # Check for fully opaque
        opaque = (data.alphas.flatten() > 0.99).sum()
        if opaque == data.num_splats:
            warnings.append("All splats are fully opaque - no transparency variation")

        # Check color distribution
        color_std = data.colors.std(axis=0)
        if color_std.max() < 0.05:
            warnings.append("Very low color variation - point cloud may appear uniform")

        # Check for duplicate positions
        if data.num_splats > 1:
            # Sample-based duplicate check for large clouds
            sample_size = min(data.num_splats, 10000)
            sample_idx = np.random.choice(data.num_splats, sample_size, replace=False)
            sample_pos = data.positions[sample_idx]
            rounded = np.round(sample_pos, decimals=4)
            _, counts = np.unique(rounded, axis=0, return_counts=True)
            duplicates = (counts > 1).sum()
            if duplicates > 0:
                pct = duplicates / sample_size * 100
                if pct > 1:
                    issues.append(f"Approximately {pct:.1f}% of splats have duplicate positions")
                    score -= 5

        # Check spatial distribution
        bb_min, bb_max = data.bounding_box
        extent = bb_max - bb_min
        if extent.max() > 1000:
            warnings.append(f"Very large spatial extent ({extent.max():.1f}) - consider normalizing")

        # Generate suggestions
        suggestions = []
        if score < 70:
            suggestions.append("Consider running repair operations to fix data integrity issues")
        if transparent > data.num_splats * 0.1:
            suggestions.append("Consider filtering out nearly transparent splats to reduce file size")
        if tiny_scales > data.num_splats * 0.05:
            suggestions.append("Consider filtering or adjusting very small scales")
        if data.num_splats > 1000000:
            suggestions.append("Large point cloud - consider subsampling for faster processing")
        if score >= 90:
            suggestions.append("Point cloud quality is good - no major issues detected")

        return {
            "score": max(0, score),
            "issues": issues,
            "warnings": warnings,
            "suggestions": suggestions,
        }

    @staticmethod
    def auto_repair(data: SplatData) -> Tuple[SplatData, List[str]]:
        """
        Automatically repair common point cloud issues.

        Args:
            data: Input SplatData

        Returns:
            Tuple of (repaired SplatData, list of repairs applied)
        """
        repairs = []
        result = data.copy()

        # Normalize quaternions
        norms = np.linalg.norm(result.rotations, axis=1)
        if not np.allclose(norms, 1.0, atol=0.1):
            result.normalize_quaternions()
            repairs.append("Normalized rotation quaternions")

        # Clamp values
        old_alpha_range = (result.alphas.min(), result.alphas.max())
        old_color_range = (result.colors.min(), result.colors.max())
        result.clamp_values()
        if old_alpha_range != (result.alphas.min(), result.alphas.max()):
            repairs.append(f"Clamped alpha values from [{old_alpha_range[0]:.4f}, {old_alpha_range[1]:.4f}] to [0, 1]")
        if old_color_range != (result.colors.min(), result.colors.max()):
            repairs.append(f"Clamped color values from [{old_color_range[0]:.4f}, {old_color_range[1]:.4f}] to [0, 1]")

        # Fix negative scales
        if (result.scales < 0).any():
            result.scales = np.abs(result.scales)
            repairs.append("Fixed negative scale values (made absolute)")

        # Fix zero scales
        zero_mask = result.scales < 1e-8
        if zero_mask.any():
            result.scales[zero_mask] = 1e-6
            repairs.append(f"Fixed {zero_mask.sum()} zero-scale splats to minimum value")

        # Fix NaN/Inf
        for name in ['positions', 'scales', 'rotations', 'colors', 'alphas']:
            arr = getattr(result, name)
            if np.isnan(arr).any():
                nan_mask = np.isnan(arr).any(axis=1) if arr.ndim > 1 else np.isnan(arr)
                clean_mask = ~nan_mask
                result = SplatEditor._apply_mask(result, clean_mask, "NaN removal")
                repairs.append(f"Removed {nan_mask.sum()} splats with NaN {name}")
                break
            if np.isinf(arr).any():
                inf_mask = np.isinf(arr).any(axis=1) if arr.ndim > 1 else np.isinf(arr)
                clean_mask = ~inf_mask
                result = SplatEditor._apply_mask(result, clean_mask, "Inf removal")
                repairs.append(f"Removed {inf_mask.sum()} splats with Inf {name}")
                break

        if not repairs:
            repairs.append("No repairs needed - data is clean")

        logger.info(f"Auto-repair completed: {len(repairs)} operations")
        return result, repairs

    # ==================== Utility ====================

    @staticmethod
    def _apply_mask(data: SplatData, mask: np.ndarray, description: str) -> SplatData:
        """Apply a boolean mask to filter splats."""
        count_before = data.num_splats
        result = SplatData(
            positions=data.positions[mask],
            scales=data.scales[mask],
            rotations=data.rotations[mask],
            colors=data.colors[mask],
            alphas=data.alphas[mask],
            sh_coefficients=data.sh_coefficients[mask] if data.sh_coefficients is not None else None,
            source_file=data.source_file,
            description=f"Filtered by {description} ({mask.sum()}/{count_before})",
        )
        logger.info(f"Filter '{description}': {count_before} -> {result.num_splats} splats")
        return result
