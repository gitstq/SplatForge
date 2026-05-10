"""Tests for SplatForge core structures."""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from splatforge.core.structures import SplatData


class TestSplatData:
    """Test SplatData core functionality."""

    def test_empty_creation(self):
        """Test creating an empty SplatData."""
        data = SplatData()
        assert data.num_splats == 0
        assert data.is_empty is True

    def test_basic_creation(self):
        """Test creating SplatData with values."""
        n = 100
        data = SplatData(
            positions=np.random.randn(n, 3).astype(np.float32),
            scales=np.random.rand(n, 3).astype(np.float32) * 0.1,
            rotations=np.tile([1, 0, 0, 0], (n, 1)).astype(np.float32),
            colors=np.random.rand(n, 3).astype(np.float32),
            alphas=np.random.rand(n, 1).astype(np.float32),
        )
        assert data.num_splats == 100
        assert data.is_empty is False
        assert data.positions.shape == (100, 3)

    def test_bounding_box(self):
        """Test bounding box calculation."""
        positions = np.array([
            [0, 0, 0],
            [10, 5, 3],
            [5, 10, 7],
        ], dtype=np.float32)
        data = SplatData(
            positions=positions,
            scales=np.ones((3, 3), dtype=np.float32) * 0.01,
            rotations=np.tile([1, 0, 0, 0], (3, 1)).astype(np.float32),
            colors=np.ones((3, 3), dtype=np.float32),
            alphas=np.ones((3, 1), dtype=np.float32),
        )
        bb_min, bb_max = data.bounding_box
        assert np.allclose(bb_min, [0, 0, 0])
        assert np.allclose(bb_max, [10, 10, 7])

    def test_center(self):
        """Test center calculation."""
        positions = np.array([[0, 0, 0], [10, 0, 0]], dtype=np.float32)
        data = SplatData(
            positions=positions,
            scales=np.ones((2, 3), dtype=np.float32) * 0.01,
            rotations=np.tile([1, 0, 0, 0], (2, 1)).astype(np.float32),
            colors=np.ones((2, 3), dtype=np.float32),
            alphas=np.ones((2, 1), dtype=np.float32),
        )
        center = data.center
        assert np.allclose(center, [5, 0, 0])

    def test_statistics(self):
        """Test statistics computation."""
        n = 1000
        data = SplatData(
            positions=np.random.randn(n, 3).astype(np.float32),
            scales=np.random.rand(n, 3).astype(np.float32) * 0.1,
            rotations=np.tile([1, 0, 0, 0], (n, 1)).astype(np.float32),
            colors=np.random.rand(n, 3).astype(np.float32),
            alphas=np.random.rand(n, 1).astype(np.float32),
        )
        stats = data.get_statistics()
        assert stats['num_splats'] == 1000
        assert 'bounding_box_min' in stats
        assert 'bounding_box_max' in stats
        assert 'position_mean' in stats
        assert 'scale_mean' in stats
        assert 'alpha_mean' in stats
        assert 'color_mean' in stats

    def test_validate_clean_data(self):
        """Test validation of clean data."""
        n = 100
        data = SplatData(
            positions=np.random.randn(n, 3).astype(np.float32),
            scales=np.random.rand(n, 3).astype(np.float32) * 0.1 + 0.01,
            rotations=np.tile([1, 0, 0, 0], (n, 1)).astype(np.float32),
            colors=np.random.rand(n, 3).astype(np.float32),
            alphas=np.random.rand(n, 1).astype(np.float32) * 0.5 + 0.5,
        )
        is_valid, issues = data.validate()
        assert is_valid is True
        assert len(issues) == 0

    def test_validate_nan_data(self):
        """Test detection of NaN values."""
        positions = np.array([[1, 2, 3], [4, float('nan'), 6]], dtype=np.float32)
        data = SplatData(
            positions=positions,
            scales=np.ones((2, 3), dtype=np.float32) * 0.01,
            rotations=np.tile([1, 0, 0, 0], (2, 1)).astype(np.float32),
            colors=np.ones((2, 3), dtype=np.float32),
            alphas=np.ones((2, 1), dtype=np.float32),
        )
        is_valid, issues = data.validate()
        assert is_valid is False
        assert any('NaN' in i for i in issues)

    def test_validate_out_of_range_alpha(self):
        """Test detection of out-of-range alpha."""
        data = SplatData(
            positions=np.array([[1, 2, 3]], dtype=np.float32),
            scales=np.ones((1, 3), dtype=np.float32) * 0.01,
            rotations=np.array([[1, 0, 0, 0]], dtype=np.float32),
            colors=np.ones((1, 3), dtype=np.float32),
            alphas=np.array([[1.5]], dtype=np.float32),
        )
        is_valid, issues = data.validate()
        assert is_valid is False

    def test_normalize_quaternions(self):
        """Test quaternion normalization."""
        rotations = np.array([[2, 0, 0, 0], [0, 3, 0, 0]], dtype=np.float32)
        data = SplatData(
            positions=np.zeros((2, 3), dtype=np.float32),
            scales=np.ones((2, 3), dtype=np.float32) * 0.01,
            rotations=rotations,
            colors=np.ones((2, 3), dtype=np.float32),
            alphas=np.ones((2, 1), dtype=np.float32),
        )
        data.normalize_quaternions()
        norms = np.linalg.norm(data.rotations, axis=1)
        assert np.allclose(norms, 1.0)

    def test_clamp_values(self):
        """Test value clamping."""
        data = SplatData(
            positions=np.zeros((1, 3), dtype=np.float32),
            scales=np.ones((1, 3), dtype=np.float32) * 0.01,
            rotations=np.array([[1, 0, 0, 0]], dtype=np.float32),
            colors=np.array([[1.5, -0.5, 0.5]], dtype=np.float32),
            alphas=np.array([[2.0]], dtype=np.float32),
        )
        data.clamp_values()
        assert data.alphas[0, 0] == 1.0
        assert data.colors[0, 0] == 1.0
        assert data.colors[0, 1] == 0.0

    def test_copy(self):
        """Test deep copy."""
        positions = np.array([[1, 2, 3]], dtype=np.float32)
        data = SplatData(
            positions=positions,
            scales=np.ones((1, 3), dtype=np.float32) * 0.01,
            rotations=np.array([[1, 0, 0, 0]], dtype=np.float32),
            colors=np.ones((1, 3), dtype=np.float32),
            alphas=np.ones((1, 1), dtype=np.float32),
        )
        copied = data.copy()
        copied.positions[0, 0] = 999
        assert data.positions[0, 0] == 1.0  # Original unchanged

    def test_repr(self):
        """Test string representation."""
        data = SplatData()
        assert 'SplatData' in repr(data)
        assert 'num_splats=0' in repr(data)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
