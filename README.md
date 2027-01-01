# MNIST Digit Recognizer (CNN)

[![CI](https://github.com/arthurpenn09/mnist-digit-recognizer/actions/workflows/ci.yml/badge.svg)](https://github.com/arthurpenn09/mnist-digit-recognizer/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A small convolutional neural network that recognizes handwritten digits (0–9). The model is trained on MNIST, and two desktop apps let you draw a digit and see the prediction.

Maintained by [arthurpenn09](https://github.com/arthurpenn09), a student in Switzerland.

## Overview

- TensorFlow / Keras CNN trained on the MNIST handwritten digit dataset
- OpenCV preprocessing that crops the stroke, fits it into a 20×20 box, and centers it on a 28×28 canvas
- Two drawing interfaces:
  - `app_gui.py`: Tkinter window with the top predicted digits and probability bars
  - `app_pygame.py`: Pygame canvas with Predict and Clear buttons
- A pretrained checkpoint at `models/mnist_cnn_model.h5`

## Model architecture

`train.py` builds this Sequential network:

| Layer | Details |
| --- | --- |
| Conv2D | 32 filters, 3×3 kernel, ReLU, input 28×28×1 |
| MaxPooling2D | 2×2 |
| Conv2D | 64 filters, 3×3 kernel, ReLU |
| MaxPooling2D | 2×2 |
| Flatten | |
| Dense | 128 units, ReLU |
| Dropout | 0.2 |
| Dense | 10 units, softmax |

Training uses the Adam optimizer, sparse categorical cross-entropy loss, batch size 64, and 15 epochs.

The checkpoint currently committed in this repository uses the same convolutional stack and dense classifier. It does not include the Dropout layer from the current training script.

## Accuracy

Evaluating the included checkpoint on the 10,000-image MNIST test set gives **98.92%** accuracy. That number is for the saved `models/mnist_cnn_model.h5` file. Retraining with `train.py` can produce a slightly different score.

## Setup

Python 3.10 or newer is recommended. On Debian/Ubuntu, Tkinter also needs the system package `python3-tk`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train

```bash
python train.py
```

The script downloads MNIST through Keras, trains the CNN, prints test accuracy, and writes `models/mnist_cnn_model.h5`.

## Predict

Run one of the drawing apps from the repository root:

```bash
python app_gui.py
```

```bash
python app_pygame.py
```

Draw a digit, then click **Predict**. Use **Clear** to start over. Both apps load `models/mnist_cnn_model.h5`. If that file is missing, run `python train.py` first.

## Tests

Install the development dependencies, then run linting and the test suite:

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

The tests cover preprocessing, model construction, and the inference path. They use tiny synthetic images and a randomly initialized network, so CI does not download MNIST or train a full model. The saved-checkpoint test only loads the file already stored in this repository.

## Project layout

- `train.py`: train and evaluate the CNN
- `model.py`: network definition
- `preprocess.py`: crop, scale, and center a drawn digit
- `inference.py`: load the checkpoint and run predictions
- `app_gui.py`: Tkinter drawing app
- `app_pygame.py`: Pygame drawing app
- `models/mnist_cnn_model.h5`: pretrained weights
- `tests/`: pytest suite

## License

This project is released under the [MIT License](LICENSE).
