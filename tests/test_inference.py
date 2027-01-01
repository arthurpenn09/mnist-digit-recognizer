from pathlib import Path

import numpy as np
import pytest

from inference import load_model, predict_probabilities, top_predictions
from preprocess import preprocess_digit_image

CHECKPOINT = Path("models/mnist_cnn_model.h5")


def test_top_predictions_orders_digits():
    probabilities = np.array([0.05, 0.10, 0.50, 0.02, 0.03, 0.04, 0.06, 0.07, 0.08, 0.05])

    ranked = top_predictions(probabilities, count=3)

    assert [digit for digit, _ in ranked] == [2, 1, 8]
    assert ranked[0][1] == pytest.approx(50.0)


def test_predict_probabilities_returns_none_for_blank_canvas():
    class DummyModel:
        def predict(self, batch, verbose=0):
            raise AssertionError("blank canvases should not reach the model")

    blank = np.zeros((64, 64), dtype=np.uint8)
    assert predict_probabilities(DummyModel(), blank) is None


@pytest.mark.skipif(not CHECKPOINT.exists(), reason="trained checkpoint is not available")
def test_saved_checkpoint_inference_shape():
    model = load_model()
    assert model is not None

    canvas = np.zeros((280, 280), dtype=np.uint8)
    canvas[70:210, 110:170] = 255
    processed = preprocess_digit_image(canvas)
    preds = predict_probabilities(model, canvas)

    assert processed.shape == (1, 28, 28, 1)
    assert preds.shape == (10,)
    assert pytest.approx(float(preds.sum()), abs=1e-5) == 1.0
    assert int(np.argmax(preds)) in range(10)
