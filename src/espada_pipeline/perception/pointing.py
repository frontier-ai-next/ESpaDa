"""Builds pointing labels from binary segmentation masks."""

from __future__ import annotations

import cv2
import numpy as np


def add_mask_padding(
    mask: np.ndarray,
    pad: int,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Adds zero padding around a mask and returns the coordinate offset."""

    padded = cv2.copyMakeBorder(
        mask,
        top=pad,
        bottom=pad,
        left=pad,
        right=pad,
        borderType=cv2.BORDER_CONSTANT,
        value=(0,),
    )
    return padded, (pad, pad)


def remove_padding_from_point(
    point: tuple[int, int],
    offset: tuple[int, int],
) -> tuple[int, int]:
    """Maps a padded point to original mask coordinates."""

    x, y = point
    offset_x, offset_y = offset
    return x - offset_x, y - offset_y


def mask_inner_point(
    mask: np.ndarray,
    pad: int = 8,
) -> tuple[int, int] | None:
    """Finds an inner mask point and maps it to original coordinates."""

    mask_u8 = (mask > 0).astype(np.uint8)
    if not np.any(mask_u8):
        return None

    padded_mask, offset = add_mask_padding(mask_u8, pad)
    distance = cv2.distanceTransform(padded_mask, cv2.DIST_L2, 5)
    _, max_value, _, max_location = cv2.minMaxLoc(distance)
    if max_value <= 0:
        return None

    point = remove_padding_from_point(max_location, offset)
    x, y = point
    height, width = mask_u8.shape
    if not (0 <= x < width and 0 <= y < height):
        return None
    return x, y


_mask_inner_point = mask_inner_point
