import os

import tensorflow as tf

from model import build_model


def main():
    # Check GPU
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        print(f"GPU available: {gpus}")
    else:
        print("No GPU found, using CPU.")

    # Load MNIST dataset
    print("Loading MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    # Normalize pixels to 0-1 range
    x_train = x_train / 255.0
    x_test = x_test / 255.0

    # Reshape for CNN input (28x28 grayscale)
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)

    model = build_model()
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.summary()

    # Train model
    print("Training model...")
    model.fit(x_train, y_train, epochs=15, batch_size=64, validation_data=(x_test, y_test))

    # Evaluate on test data
    test_loss, test_acc = model.evaluate(x_test, y_test)
    print(f"\nTest Accuracy: {test_acc * 100:.2f}%")

    # Save trained weights
    os.makedirs("models", exist_ok=True)
    model.save("models/mnist_cnn_model.h5")
    print("Saved model to models/mnist_cnn_model.h5")


if __name__ == "__main__":
    main()
