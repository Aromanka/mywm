"""
food_encoder module for encoding food images into action vectors.

This module provides:
- ImageEncoder: Encodes food images to VAE latent vectors (256-dim)
- Configuration constants for model paths
"""

from .encode import ImageEncoder
from .config import (
    SAVED_SFT_PATH,
    VAE_CHECKPOINT_PATH,
    VAE_CONFIG_PATH,
    COLLATE_DATA_PATH,
)

__all__ = [
    'ImageEncoder',
    'SAVED_SFT_PATH',
    'VAE_CHECKPOINT_PATH',
    'VAE_CONFIG_PATH',
    'COLLATE_DATA_PATH',
]

