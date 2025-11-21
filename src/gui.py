import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

model = load_model("results/stego_model.h5")
IMG_SIZE = 128

def predict(img_path):
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_array)
    return "Stego 🕵️" if prediction[0][0] > 0.5 else "Clean ✅"

def open_image():
    file_path = filedialog.askopenfilename()
    if file_path:
        img = Image.open(file_path)
        img = img.resize((250, 250))
        img_tk = ImageTk.PhotoImage(img)
        panel.config(image=img_tk)
        panel.image = img_tk

        result = predict(file_path)
        result_label.config(text=f"Prediction: {result}")

root = tk.Tk()
root.title("Steganography Image Detector")

panel = tk.Label(root)
panel.pack()

btn = tk.Button(root, text="Open Image", command=open_image)
btn.pack(pady=10)

result_label = tk.Label(root, text="Prediction: ")
result_label.pack(pady=10)

root.mainloop()
