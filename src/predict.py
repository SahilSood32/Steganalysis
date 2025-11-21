import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

def predict_single(model_path, img_path):
    model = load_model(model_path)
    img = image.load_img(img_path, target_size=(128, 128))
    x = image.img_to_array(img) / 255.0
    x = np.expand_dims(x, axis=0)

    prediction = model.predict(x)[0][0]
    print("🧩 Prediction:", "Stego" if prediction > 0.5 else "Cover")


if __name__ == "__main__":
    model_path = "results/stego_model_final.h5"   # or 'stego_model_best.h5' if you used callbacks
    img_path = "D:/archiveee/test/stego/image_05975_eth_1.png"            # path to your test image
    predict_single(model_path, img_path)
