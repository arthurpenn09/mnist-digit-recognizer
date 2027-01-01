import numpy as np

from preprocess import preprocess_digit_image


def test_empty_image_returns_none():
    blank = np.zeros((280, 280), dtype=np.uint8)
    assert preprocess_digit_image(blank) is None


def test_none_input_returns_none():
    assert preprocess_digit_image(None) is None


def test_preprocess_output_shape_and_range():
    canvas = np.zeros((280, 280), dtype=np.uint8)
    canvas[90:190, 120:160] = 255

    processed = preprocess_digit_image(canvas)

    assert processed is not None
    assert processed.shape == (1, 28, 28, 1)
    assert processed.dtype == np.float32
    assert processed.min() >= 0.0
    assert processed.max() <= 1.0
    assert processed.max() > 0.0


def test_preprocess_centers_off_center_stroke():
    canvas = np.zeros((280, 280), dtype=np.uint8)
    canvas[12:48, 8:28] = 255

    processed = preprocess_digit_image(canvas)[0, :, :, 0]
    rows, cols = np.nonzero(processed)

    assert abs(rows.mean() - 13.5) < 4.0
    assert abs(cols.mean() - 13.5) < 4.0


def test_preprocess_accepts_rgb_canvas():
    canvas = np.zeros((120, 120, 3), dtype=np.uint8)
    canvas[30:90, 50:70] = (255, 255, 255)

    processed = preprocess_digit_image(canvas)

    assert processed is not None
    assert processed.shape == (1, 28, 28, 1)
