"""Load the trained checkpoint and run digit predictions."""

import os

import numpy as np
import tensorflow as tf

from preprocess import preprocess_digit_image

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))


def candidate_model_paths():
    """Return checkpoint locations relative to the repo and the current directory."""
    return [
        os.path.join(ROOT_DIR, "models", "mnist_cnn_model.h5"),
        os.path.join(ROOT_DIR, "mnist_cnn_model.h5"),
        os.path.join("models", "mnist_cnn_model.h5"),
        "mnist_cnn_model.h5",
    ]


def load_model():
    """Load the first readable checkpoint, or return None if none can be opened."""
    seen = set()
    for path in candidate_model_paths():
        normalized = os.path.abspath(path)
        if normalized in seen or not os.path.exists(path):
            continue
        seen.add(normalized)
        try:
            return tf.keras.models.load_model(path)
        except Exception as exc:
            print(f"Could not load model from {path}: {exc}")
    return None


def predict_probabilities(model, img_array):
    """Return a length-10 probability vector for a drawn digit image.

    Returns None when the image is empty or no model is available.
    """
    if model is None:
        return None
    batch = preprocess_digit_image(img_array)
    if batch is None:
        return None
    return model.predict(batch, verbose=0)[0]


def top_predictions(probabilities, count=3):
    """Return (digit, confidence_percent) pairs sorted from most to least likely."""
    if probabilities is None:
        return []
    indices = np.argsort(probabilities)[::-1][:count]
    return [(int(idx), float(probabilities[idx]) * 100.0) for idx in indices]
