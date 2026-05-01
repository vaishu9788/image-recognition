import numpy as np
import cv2
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions

# Load pre-trained model
model = MobileNetV2(weights='imagenet')

def predict_image(image_path):
    img = cv2.imread(image_path)

    if img is None:
        print("Error: Image not found!")
        return

    img = cv2.resize(img, (224, 224))
    img = np.array(img, dtype=np.float32)
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)

    preds = model.predict(img)
    decoded = decode_predictions(preds, top=3)[0]

    print("\n🔍 Predictions:")
    for i, (_, label, prob) in enumerate(decoded):
        print(f"{i+1}. {label}: {round(prob*100, 2)}%")

# Run program
if __name__ == "__main__":
    path = input("Enter image path: ")
    predict_image(path)