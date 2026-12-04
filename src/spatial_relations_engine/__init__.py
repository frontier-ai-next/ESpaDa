"""Spatial Relations Engine for deterministic egocentric scene geometry."""

from .api import make_relations
from .schemas import (
    CAMERA_CENTRIC_FRAME,
    CANONICAL_FRAME,
    GRAVITY_ALIGNED_FRAME,
    EngineConfig,
)

__all__ = [
    "make_relations",
    "EngineConfig",
    "CAMERA_CENTRIC_FRAME",
    "GRAVITY_ALIGNED_FRAME",
    "CANONICAL_FRAME",
]

