import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import sys
import matplotlib.pyplot as plt

# Load HDF5 model
MODEL_PATH = "models/best_model_v2.h5"
model = keras.models.load_model(MODEL_PATH)

def predict_image(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    print("\n Running prediction...\n")
    prediction = model.predict(img_array)[0][0]

    # Correct interpretation
    if prediction >= 0.5:
        label = "REAL"
        confidence = prediction * 100
        color = "🟩"
    else:
        label = "FAKE"
        confidence = (1 - prediction) * 100
        color = "🟥"

    result_text = f"{color} {label} — {confidence:.2f}%"

    plt.imshow(img)
    plt.title(result_text)
    plt.axis("off")
    plt.show()

    print(result_text)
    print("\n Prediction Completed!\n")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Please provide an image path")
        print("Example:")
        print("python predict_image.py path/to/image.jpg")
    else:
        img_path = sys.argv[1]
        predict_image(img_path)
