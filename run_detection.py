import tensorflow as tf
import numpy as np
from PIL import Image
import os

# Load the Keras model
model = tf.keras.models.load_model(r'C:\Users\Lenovo\garbage_detection_system\Model\keras_model.h5', compile=False)

# Load the labels
with open(r'C:\Users\Lenovo\garbage_detection_system\Model\labels.txt', 'r') as f:
    labels = f.read().splitlines()

# Path to the waste images folder
waste_folder = r'C:\Users\Lenovo\garbage_detection_system\Waste'

# Loop through the images in the folder
for image_name in os.listdir(waste_folder):
    image_path = os.path.join(waste_folder, image_name)

    # Open and preprocess the image
    image = Image.open(image_path).convert('RGB').resize((224, 224))
    image_array = np.array(image)
    # The model expects a 4D tensor, so we add a batch dimension
    image_array = np.expand_dims(image_array, axis=0)
    # Normalize the image
    image_array = image_array / 255.0

    # Make a prediction
    prediction = model.predict(image_array)
    predicted_label_index = np.argmax(prediction)
    predicted_label = labels[predicted_label_index]

    print(f'Image: {image_name}, Prediction: {predicted_label}')
