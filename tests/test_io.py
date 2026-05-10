"""Tests for SplatForge I/O operations."""

import sys
import os
import numpy as np
import pytest
import tempfile
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from splatforge.core.structures import SplatData
from splatforge.core.io_handler import SplatIO
from splatforge.utils.helpers import create_sample_cloud


class TestPLYIO:
    """Test PLY file I/O."""

    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.data = create_sample_cloud(100, 'sphere', seed=42)

    def test_write_and_read_ascii_ply(self):
        """Test ASCII PLY round-trip."""
        filepath = os.path.join(self.tmpdir, 'test.ply')
        SplatIO.write_ply(self.data, filepath, binary=False)
        assert os.path.exists(filepath)

        loaded = SplatIO.read_ply(filepath)
        assert loaded.num_splats == self.data.num_splats
        assert np.allclose(loaded.positions, self.data.positions, atol=1e-4)

    def test_write_and_read_binary_ply(self):
        """Test binary PLY round-trip."""
        filepath = os.path.join(self.tmpdir, 'test_binary.ply')
        SplatIO.write_ply(self.data, filepath, binary=True)
        assert os.path.exists(filepath)

        loaded = SplatIO.read_ply(filepath)
        assert loaded.num_splats == self.data.num_splats
        assert np.allclose(loaded.positions, self.data.positions, atol=1e-4)

    def test_file_not_found(self):
        """Test error on missing file."""
        with pytest.raises(FileNotFoundError):
            SplatIO.read_ply('/nonexistent/path.ply')


class TestSplatIO:
    """Test SPLAT file I/O."""

    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.data = create_sample_cloud(100, 'sphere', seed=42)

    def test_write_and_read_splat(self):
        """Test SPLAT round-trip."""
        filepath = os.path.join(self.tmpdir, 'test.splat')
        SplatIO.write_splat(self.data, filepath)
        assert os.path.exists(filepath)

        loaded = SplatIO.read_splat(filepath)
        assert loaded.num_splats == self.data.num_splats
        assert np.allclose(loaded.positions, self.data.positions, atol=1e-2)


class TestJSONIO:
    """Test JSON file I/O."""

    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.data = create_sample_cloud(50, 'cube', seed=42)

    def test_write_and_read_json(self):
        """Test JSON round-trip."""
        filepath = os.path.join(self.tmpdir, 'test.json')
        SplatIO.write_json(self.data, filepath)
        assert os.path.exists(filepath)

        loaded = SplatIO.read_json(filepath)
        assert loaded.num_splats == self.data.num_splats
        assert np.allclose(loaded.positions, self.data.positions, atol=1e-6)


class TestAutoIO:
    """Test auto-detection I/O."""

    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.data = create_sample_cloud(50, 'sphere', seed=42)

    def test_auto_read_ply(self):
        """Test auto-read PLY."""
        filepath = os.path.join(self.tmpdir, 'auto.ply')
        SplatIO.write_ply(self.data, filepath)
        loaded = SplatIO.auto_read(filepath)
        assert loaded.num_splats == self.data.num_splats

    def test_auto_read_splat(self):
        """Test auto-read SPLAT."""
        filepath = os.path.join(self.tmpdir, 'auto.splat')
        SplatIO.write_splat(self.data, filepath)
        loaded = SplatIO.auto_read(filepath)
        assert loaded.num_splats == self.data.num_splats

    def test_auto_read_json(self):
        """Test auto-read JSON."""
        filepath = os.path.join(self.tmpdir, 'auto.json')
        SplatIO.write_json(self.data, filepath)
        loaded = SplatIO.auto_read(filepath)
        assert loaded.num_splats == self.data.num_splats

    def test_auto_read_unsupported(self):
        """Test error on unsupported format."""
        with pytest.raises(ValueError):
            SplatIO.auto_read('test.xyz')

    def test_auto_write(self):
        """Test auto-write."""
        filepath = os.path.join(self.tmpdir, 'auto_out.ply')
        SplatIO.auto_write(self.data, filepath)
        assert os.path.exists(filepath)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
