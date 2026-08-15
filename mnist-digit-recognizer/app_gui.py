import os
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import cv2
from PIL import Image, ImageDraw
import tensorflow as tf


class DigitRecognizerGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("MNIST Digit Recognizer")
        self.root.geometry("600x440")
        self.root.resizable(False, False)

        self.canvas_size = 280
        self.brush_size = 14
        self.last_x = None
        self.last_y = None

        # Load trained CNN model
        self.model = self.load_model()

        # In-memory image to draw on
        self.image = Image.new("L", (self.canvas_size, self.canvas_size), color=0)
        self.draw = ImageDraw.Draw(self.image)

        self.setup_ui()

    def load_model(self):
        paths = ["models/mnist_cnn_model.h5", "mnist_cnn_model.h5"]
        for p in paths:
            if os.path.exists(p):
                try:
                    return tf.keras.models.load_model(p)
                except Exception as e:
                    print(f"Could not load model from {p}: {e}")
        return None

    def setup_ui(self):
        title_label = tk.Label(
            self.root,
            text="Draw a digit (0-9)",
            font=("Arial", 14, "bold")
        )
        title_label.pack(pady=10)

        main_frame = tk.Frame(self.root)
        main_frame.pack(padx=20, pady=5, fill=tk.BOTH, expand=True)

        # Drawing area
        left_col = tk.Frame(main_frame)
        left_col.pack(side=tk.LEFT, padx=(0, 20))

        self.canvas = tk.Canvas(
            left_col,
            width=self.canvas_size,
            height=self.canvas_size,
            bg="black",
            cursor="cross"
        )
        self.canvas.pack()

        self.canvas.bind("<Button-1>", self.start_drawing)
        self.canvas.bind("<B1-Motion>", self.draw_line)
        self.canvas.bind("<ButtonRelease-1>", self.stop_drawing)

        # Buttons
        btn_frame = tk.Frame(left_col)
        btn_frame.pack(fill=tk.X, pady=(10, 0))

        predict_btn = tk.Button(
            btn_frame,
            text="Predict",
            command=self.predict_digit,
            bg="#2b6cb0",
            fg="white",
            font=("Arial", 10, "bold"),
            padx=10,
            pady=4
        )
        predict_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 5))

        clear_btn = tk.Button(
            btn_frame,
            text="Clear",
            command=self.clear_canvas,
            font=("Arial", 10),
            padx=10,
            pady=4
        )
        clear_btn.pack(side=tk.RIGHT, expand=True, fill=tk.X, padx=(5, 0))

        # Prediction and confidence panel
        right_col = tk.Frame(main_frame, padx=15, pady=10)
        right_col.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        tk.Label(right_col, text="Prediction:", font=("Arial", 11)).pack(anchor="w")

        self.pred_label = tk.Label(
            right_col,
            text="-",
            font=("Arial", 36, "bold"),
            fg="#2b6cb0"
        )
        self.pred_label.pack(pady=5)

        tk.Label(right_col, text="Top Confidence:", font=("Arial", 10, "bold")).pack(anchor="w", pady=(10, 5))

        self.prob_bars = []
        for i in range(3):
            row = tk.Frame(right_col)
            row.pack(fill=tk.X, pady=4)

            lbl = tk.Label(row, text="Digit - :", font=("Arial", 9), width=8, anchor="w")
            lbl.pack(side=tk.LEFT)

            progress = ttk.Progressbar(row, orient="horizontal", length=120, mode="determinate")
            progress.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)

            pct_lbl = tk.Label(row, text="0%", font=("Arial", 9), width=6, anchor="e")
            pct_lbl.pack(side=tk.RIGHT)

            self.prob_bars.append((lbl, progress, pct_lbl))

    def start_drawing(self, event):
        self.last_x = event.x
        self.last_y = event.y

    def draw_line(self, event):
        if self.last_x is not None and self.last_y is not None:
            self.canvas.create_line(
                self.last_x, self.last_y, event.x, event.y,
                width=self.brush_size, fill="white", capstyle=tk.ROUND, smooth=True
            )
            self.draw.line(
                [self.last_x, self.last_y, event.x, event.y],
                fill=255, width=self.brush_size
            )
        self.last_x = event.x
        self.last_y = event.y

    def stop_drawing(self, event):
        self.last_x = None
        self.last_y = None

    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (self.canvas_size, self.canvas_size), color=0)
        self.draw = ImageDraw.Draw(self.image)
        self.pred_label.config(text="-")
        for lbl, progress, pct_lbl in self.prob_bars:
            lbl.config(text="Digit - :")
            progress["value"] = 0
            pct_lbl.config(text="0%")

    def preprocess_image(self):
        img_array = np.array(self.image)
        if np.max(img_array) == 0:
            return None

        # Find bounding box around the drawing
        coords = cv2.findNonZero(img_array)
        x, y, w, h = cv2.boundingRect(coords)
        cropped = img_array[y:y+h, x:x+w]

        # Fit into a 20x20 box preserving aspect ratio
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

        # Center in 28x28
        final_img = np.zeros((28, 28), dtype=np.uint8)
        pad_top = (28 - rows) // 2
        pad_left = (28 - cols) // 2
        final_img[pad_top:pad_top+rows, pad_left:pad_left+cols] = resized

        # Normalize to 0-1
        normalized = final_img.astype("float32") / 255.0
        return normalized.reshape(1, 28, 28, 1)

    def predict_digit(self):
        if self.model is None:
            messagebox.showerror("Error", "No trained model found. Run train.py first.")
            return

        input_data = self.preprocess_image()
        if input_data is None:
            messagebox.showwarning("Warning", "Please draw a number first.")
            return

        preds = self.model.predict(input_data, verbose=0)[0]
        top_indices = np.argsort(preds)[::-1]

        best_digit = top_indices[0]
        self.pred_label.config(text=f"{best_digit}")

        for i in range(3):
            idx = top_indices[i]
            conf = float(preds[idx]) * 100
            lbl, progress, pct_lbl = self.prob_bars[i]
            lbl.config(text=f"Digit {idx}:")
            progress["value"] = conf
            pct_lbl.config(text=f"{conf:.1f}%")


if __name__ == "__main__":
    root = tk.Tk()
    app = DigitRecognizerGUI(root)
    root.mainloop()
