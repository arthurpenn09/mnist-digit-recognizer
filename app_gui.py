import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from PIL import Image, ImageDraw

from inference import load_model, predict_probabilities, top_predictions
from preprocess import preprocess_digit_image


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
        self.model = load_model()

        # In-memory image to draw on
        self.image = Image.new("L", (self.canvas_size, self.canvas_size), color=0)
        self.draw = ImageDraw.Draw(self.image)

        self.setup_ui()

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

        tk.Label(
            right_col, text="Top Confidence:", font=("Arial", 10, "bold")
        ).pack(anchor="w", pady=(10, 5))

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
        return preprocess_digit_image(np.array(self.image))

    def predict_digit(self):
        if self.model is None:
            messagebox.showerror("Error", "No trained model found. Run train.py first.")
            return

        preds = predict_probabilities(self.model, np.array(self.image))
        if preds is None:
            messagebox.showwarning("Warning", "Please draw a number first.")
            return

        ranked = top_predictions(preds, count=3)
        best_digit = ranked[0][0]
        self.pred_label.config(text=f"{best_digit}")

        for i, (idx, conf) in enumerate(ranked):
            lbl, progress, pct_lbl = self.prob_bars[i]
            lbl.config(text=f"Digit {idx}:")
            progress["value"] = conf
            pct_lbl.config(text=f"{conf:.1f}%")


if __name__ == "__main__":
    root = tk.Tk()
    app = DigitRecognizerGUI(root)
    root.mainloop()
