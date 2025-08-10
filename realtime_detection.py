
import cv2
import tensorflow as tf
import numpy as np
from PIL import Image

# Load the Keras model
model = tf.keras.models.load_model(r'C:\Users\Lenovo\garbage_detection_system\Model\keras_model.h5', compile=False)

# Load the labels
with open(r'C:\Users\Lenovo\garbage_detection_system\Model\labels.txt', 'r') as f:
    labels = f.read().splitlines()

# Open the webcam
cap = cv2.VideoCapture(0)

while True:
    # Read a frame from the webcam
    ret, frame = cap.read()
    if not ret:
        break

    # Preprocess the frame
    # Convert the frame to a PIL image
    pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    # Resize the image
    resized_image = pil_image.resize((224, 224))
    # Convert the image to a numpy array
    image_array = np.array(resized_image)
    # Add a batch dimension
    image_array = np.expand_dims(image_array, axis=0)
    # Normalize the image
    image_array = image_array / 255.0

    # Make a prediction
    prediction = model.predict(image_array)
    predicted_label_index = np.argmax(prediction)
    predicted_label = labels[predicted_label_index]

    # Display the prediction on the frame
    cv2.putText(frame, f'Prediction: {predicted_label}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Display the frame
    cv2.imshow('Webcam', frame)

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and close the window
cap.release()
cv2.destroyAllWindows()
