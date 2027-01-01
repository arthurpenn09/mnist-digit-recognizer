"""MNIST-style preprocessing for handwritten digit images."""

import cv2
import numpy as np


def preprocess_digit_image(img_array):
    """Crop, fit into a 20x20 box, and center a digit on a 28x28 canvas.

    Accepts a 2D grayscale array or an RGB/BGR image with a light stroke on a
    dark background, matching the MNIST convention. Returns a float32 batch of
    shape (1, 28, 28, 1) with values in [0, 1], or None when the image is empty.
    """
    if img_array is None:
        return None

    image = np.asarray(img_array)
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if image.ndim != 2 or image.size == 0:
        return None

    if np.max(image) == 0:
        return None

    coords = cv2.findNonZero(image)
    if coords is None:
        return None

    x, y, w, h = cv2.boundingRect(coords)
    cropped = image[y : y + h, x : x + w]

    rows, cols = cropped.shape
    if rows > cols:
        factor = 20.0 / rows
        rows = 20
        cols = int(round(cols * factor))
    else:
        factor = 20.0 / cols
        cols = 20
        rows = int(round(rows * factor))

    cols = max(1, cols)
    rows = max(1, rows)
    resized = cv2.resize(cropped, (cols, rows), interpolation=cv2.INTER_AREA)

    final_img = np.zeros((28, 28), dtype=np.uint8)
    pad_top = (28 - rows) // 2
    pad_left = (28 - cols) // 2
    final_img[pad_top : pad_top + rows, pad_left : pad_left + cols] = resized

    normalized = final_img.astype("float32") / 255.0
    return normalized.reshape(1, 28, 28, 1)
