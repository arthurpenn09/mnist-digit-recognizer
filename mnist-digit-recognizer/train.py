import os
import tensorflow as tf
from tensorflow.keras import layers, models


def main():
    # Check GPU
    gpus = tf.config.list_physical_devices('GPU')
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

    # Build CNN model
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(10, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    model.summary()

    # Train model
    print("Training model...")
    model.fit(x_train, y_train, epochs=15, batch_size=64, validation_data=(x_test, y_test))

    # Evaluate on test data
    test_loss, test_acc = model.evaluate(x_test, y_test)
    print(f"\nTest Accuracy: {test_acc * 100:.2f}%")

    # Save trained weights
    os.makedirs('models', exist_ok=True)
    model.save('models/mnist_cnn_model.h5')
    print("Saved model to models/mnist_cnn_model.h5")


if __name__ == '__main__':
    main()
