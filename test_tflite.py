import tensorflow as tf
import numpy as np
from PIL import Image

# Load TFLite model and allocate tensors
interpreter = tf.lite.Interpreter(model_path='recycle_classifier.tflite')
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Load and preprocess an example image (adjust path)
img = Image.open('data/plastic/plastic1.jpg').resize((160,160))
input_data = np.array(img, dtype=np.float32) / 255.0
input_data = np.expand_dims(input_data, axis=0)  # Add batch dimension

interpreter.set_tensor(input_details[0]['index'], input_data)
interpreter.invoke()
output_data = interpreter.get_tensor(output_details[0]['index'])

predicted_class = np.argmax(output_data)
print(f"Predicted class index: {predicted_class}")
