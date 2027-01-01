import numpy as np

from model import build_model


def test_build_model_shapes():
    model = build_model()

    assert model.input_shape == (None, 28, 28, 1)
    assert model.output_shape == (None, 10)
    assert model.count_params() > 0


def test_untrained_model_predicts_probability_batch():
    model = build_model()
    batch = np.random.default_rng(0).random((4, 28, 28, 1), dtype=np.float32)

    preds = model.predict(batch, verbose=0)

    assert preds.shape == (4, 10)
    np.testing.assert_allclose(preds.sum(axis=1), np.ones(4), atol=1e-5)
    assert np.all(preds >= 0.0)
