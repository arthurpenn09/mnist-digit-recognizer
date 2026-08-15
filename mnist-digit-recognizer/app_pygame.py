import os
import sys
import numpy as np
import cv2
import pygame
import tensorflow as tf


def load_model():
    paths = ["models/mnist_cnn_model.h5", "mnist_cnn_model.h5"]
    for p in paths:
        if os.path.exists(p):
            return tf.keras.models.load_model(p)
    return None


def preprocess_drawing(screen_array):
    cropped = screen_array[:500, :500]
    resized = cv2.resize(cropped, (28, 28), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    gray = gray.astype("float32") / 255.0
    return gray.reshape(1, 28, 28, 1)


def main():
    pygame.init()
    width, height = 500, 600
    window = pygame.display.set_mode((width, height))
    pygame.display.set_caption('Digit Recognizer')

    BLACK = (0, 0, 0)
    WHITE = (255, 255, 255)
    GRAY = (100, 100, 100)
    BLUE = (40, 100, 200)

    drawing = False
    prediction = None
    confidence = 0.0

    btn_predict = pygame.Rect(50, 520, 160, 50)
    btn_clear = pygame.Rect(290, 520, 160, 50)

    model = load_model()
    clock = pygame.time.Clock()
    window.fill(BLACK)

    font = pygame.font.SysFont("Arial", 22, bold=True)

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            if event.type == pygame.MOUSEBUTTONDOWN:
                if btn_predict.collidepoint(event.pos):
                    if model is not None:
                        pixels = pygame.surfarray.array3d(window)
                        pixels = np.transpose(pixels, (1, 0, 2))
                        inp = preprocess_drawing(pixels)
                        preds = model.predict(inp, verbose=0)[0]
                        prediction = int(np.argmax(preds))
                        confidence = float(preds[prediction]) * 100
                elif btn_clear.collidepoint(event.pos):
                    window.fill(BLACK)
                    prediction = None
                elif event.button == 1 and event.pos[1] < 500:
                    drawing = True

            if event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    drawing = False

        if drawing:
            mx, my = pygame.mouse.get_pos()
            if my < 500:
                pygame.draw.circle(window, WHITE, (mx, my), 12)

        # Draw bottom control panel
        pygame.draw.rect(window, (40, 40, 40), (0, 500, width, 100))
        pygame.draw.rect(window, BLUE, btn_predict)
        pygame.draw.rect(window, GRAY, btn_clear)

        window.blit(font.render("Predict", True, WHITE), (btn_predict.x + 45, btn_predict.y + 12))
        window.blit(font.render("Clear", True, WHITE), (btn_clear.x + 55, btn_clear.y + 12))

        if prediction is not None:
            res_text = font.render(f"Prediction: {prediction} ({confidence:.1f}%)", True, (100, 200, 255))
            pygame.draw.rect(window, (20, 20, 20), (0, 0, width, 35))
            window.blit(res_text, (15, 6))

        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    main()
