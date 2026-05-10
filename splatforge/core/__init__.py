"""Core package for 3D Gaussian Splat data structures and operations."""

from .structures import SplatData
from .io_handler import SplatIO
from .editor import SplatEditor

__all__ = ['SplatData', 'SplatIO', 'SplatEditor']
