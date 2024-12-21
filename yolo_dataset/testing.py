import numpy as np
import tensorflow as tf
from PIL import Image
import os

# Path to your TFLite model and test image
TFLITE_MODEL_PATH = "final_angle_regression_model.tflite"
TEST_IMAGE_PATH = "test_image.jpg"

# Load the TFLite model
interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL_PATH)
interpreter.allocate_tensors()

# Get input and output details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Preprocess the test image
def preprocess_image(img_path):
    img = Image.open(img_path).convert("RGB")
    img = img.resize((224, 224))  # Resize to model input size
    img_array = np.array(img, dtype=np.float32) / 255.0  # Normalize to [0, 1]
    return np.expand_dims(img_array, axis=0)  # Add batch dimension

# Run inference
def run_inference(image_path):
    input_image = preprocess_image(image_path)
    interpreter.set_tensor(input_details[0]['index'], input_image)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])[0]
    return output

# Predict angle and gauge value
output = run_inference(TEST_IMAGE_PATH)
pred_sin, pred_cos = output[0], output[1]
pred_angle = np.degrees(np.arctan2(pred_sin, pred_cos))

# Map angle to gauge value (adjust min/max values based on your gauge)
def map_angle_to_gauge_value(angle, min_value=0, max_value=100, min_angle=-90, max_angle=90):
    angle = max(min(angle, max_angle), min_angle)  # Clamp angle to min/max
    return min_value + (angle - min_angle) / (max_angle - min_angle) * (max_value - min_value)

gauge_value = map_angle_to_gauge_value(pred_angle)


pred_angle = -0.01
print(f"Predicted Angle: {pred_angle:.2f}°")


print(f"Gauge Value: {gauge_value:.2f}")
