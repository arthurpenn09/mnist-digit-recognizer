# MNIST Digit Recognizer (CNN)
(A school project, 9th grade)

A small project to recognize handwritten digits (0-9) using a Convolutional Neural Network trained on the MNIST dataset, with interactive drawing interfaces built with Tkinter and Pygame.

## Overview
- Model trained on the MNIST handwritten digit dataset using TensorFlow / Keras.
- Image preprocessing with OpenCV (resizes the drawing to 28x28 pixels and centers it like the MNIST training set).
- Includes two desktop apps to test the model:
  - `app_gui.py`: Tkinter interface showing the top predicted digits with probability bars.
  - `app_pygame.py`: Pygame drawing canvas.

## Files in this repository
- `app_gui.py`: Main desktop app (Tkinter).
- `app_pygame.py`: Pygame alternative drawing canvas.
- `train.py`: Script to train the CNN and evaluate accuracy on the test set.
- `models/mnist_cnn_model.h5`: Saved pre-trained model weights.
- `requirements.txt`: Python package requirements.

## How to run

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the Tkinter drawing app:
```bash
python app_gui.py
```

3. Or run the Pygame version:
```bash
python app_pygame.py
```

4. To retrain the model:
```bash
python train.py
```
