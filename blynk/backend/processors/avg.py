"""Averaging image processor.

Expands every image to a canvas the size of the largest input, pins each
image to the top-right corner, and averages the pixels covering each cell.
Pixels covered by no image are returned as black.
"""

import numpy as np
from PIL import Image


def process(images: list[Image.Image]) -> Image.Image:
    """Average a list of images into a single image.

    Args:
        images: Decoded images. Everything is converted to RGB internally.

    Returns:
        A new RGB image sized to the largest input width and height.
    """
    frames = [
        np.array(image.convert("RGB"), dtype=np.float32) for image in images
    ]

    width = max(frame.shape[1] for frame in frames)
    height = max(frame.shape[0] for frame in frames)
    totals = np.zeros((height, width, 3), dtype=np.float32)
    counts = np.zeros((height, width), dtype=np.float32)

    for frame in frames:
        image_height, image_width = frame.shape[:2]
        x = width - image_width
        totals[:image_height, x:] += frame
        counts[:image_height, x:] += 1

    averaged = np.divide(
        totals,
        counts[:, :, None],
        out=np.zeros_like(totals),
        where=counts[:, :, None] != 0,
    ).round().astype(np.uint8)
    return Image.fromarray(averaged)

