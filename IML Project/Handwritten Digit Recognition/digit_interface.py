import tkinter as tk
from tkinter import *
import PIL
from PIL import Image, ImageDraw, ImageOps
import numpy as np
import tensorflow as tf

# Load the trained model
model = tf.keras.models.load_model("mnist_model.h5")

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Digit Recognizer")
        self.canvas = Canvas(self, width=280, height=280, bg='white')
        self.canvas.pack()
        
        self.label = Label(self, text="Draw a digit and click Predict", font=("Arial", 16))
        self.label.pack()

        self.button_frame = Frame(self)
        self.button_frame.pack()

        Button(self.button_frame, text="Predict", command=self.predict).pack(side=LEFT)
        Button(self.button_frame, text="Clear", command=self.clear).pack(side=RIGHT)

        self.image = PIL.Image.new("L", (280, 280), color=255)
        self.draw = ImageDraw.Draw(self.image)

        self.canvas.bind("<B1-Motion>", self.draw_lines)

    def draw_lines(self, event):
        x, y = event.x, event.y
        r = 8
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill='black')
        self.draw.ellipse([x - r, y - r, x + r, y + r], fill=0)

    def clear(self):
        self.canvas.delete("all")
        self.draw.rectangle([0, 0, 280, 280], fill=255)
        self.label.config(text="Draw a digit and click Predict")

    def predict(self):
        # Resize to 28x28 and invert colors
        img = self.image.resize((28, 28))
        img = ImageOps.invert(img)
        img_array = np.array(img) / 255.0
        img_array = img_array.reshape(1, 28, 28)

        # Make prediction
        pred = model.predict(img_array)
        digit = np.argmax(pred)
        self.label.config(text=f"Predicted Digit: {digit}")

if __name__ == "__main__":
    app = App()
    app.mainloop()
