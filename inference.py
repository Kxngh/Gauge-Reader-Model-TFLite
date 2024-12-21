import numpy as np
import tensorflow as tf
from PIL import Image

# Paths to models
OBJECT_DETECTION_MODEL_PATH = "best-fp16.tflite"  # Model for min/max/needle detection
ANGLE_REGRESSION_MODEL_PATH = "final_angle_regression_model.tflite"  # Model for angle prediction

# Load both models
object_interpreter = tf.lite.Interpreter(model_path=OBJECT_DETECTION_MODEL_PATH)
angle_interpreter = tf.lite.Interpreter(model_path=ANGLE_REGRESSION_MODEL_PATH)
object_interpreter.allocate_tensors()
angle_interpreter.allocate_tensors()

# Get input and output details for both models
object_input_details = object_interpreter.get_input_details()
object_output_details = object_interpreter.get_output_details()
angle_input_details = angle_interpreter.get_input_details()
angle_output_details = angle_interpreter.get_output_details()

# Preprocess image
def preprocess_image(image_path, size):
    img = Image.open(image_path).convert("RGB")
    img = img.resize(size)
    img_array = np.array(img, dtype=np.float32) / 255.0  # Normalize to [0, 1]
    return np.expand_dims(img_array, axis=0), img

# Run object detection
def run_object_detection(image_path):
    input_image, original_image = preprocess_image(image_path, (640, 640))  # Adjust size as per object model
    object_interpreter.set_tensor(object_input_details[0]['index'], input_image)
    object_interpreter.invoke()

    # Extract outputs for min value, max value, needle base, and needle tip
    min_value_box = object_interpreter.get_tensor(object_output_details[0]['index'])
    max_value_box = object_interpreter.get_tensor(object_output_details[1]['index'])
    needle_base_box = object_interpreter.get_tensor(object_output_details[2]['index'])
    needle_tip_box = object_interpreter.get_tensor(object_output_details[3]['index'])

    return min_value_box, max_value_box, needle_base_box, needle_tip_box, original_image

# Map normalized bounding box to image coordinates
def get_coordinates_from_box(box, image_size):
    width, height = image_size
    ymin, xmin, ymax, xmax = box[0]  # Assuming box is [ymin, xmin, ymax, xmax]
    xmin, xmax = int(xmin * width), int(xmax * width)
    ymin, ymax = int(ymin * height), int(ymax * height)
    return (xmin, ymin, xmax, ymax)

# Crop region from image
def crop_region(image, coords1, coords2):
    x1, y1, _, _ = coords1
    x2, y2, _, _ = coords2
    xmin, xmax = min(x1, x2), max(x1, x2)
    ymin, ymax = min(y1, y2), max(y1, y2)
    return image.crop((xmin, ymin, xmax, ymax))

# Run angle regression
def run_angle_regression(cropped_image):
    input_image = cropped_image.resize((224, 224))  # Resize to model input size
    input_array = np.expand_dims(np.array(input_image, dtype=np.float32) / 255.0, axis=0)
    angle_interpreter.set_tensor(angle_input_details[0]['index'], input_array)
    angle_interpreter.invoke()

    output = angle_interpreter.get_tensor(angle_output_details[0]['index'])[0]
    pred_sin, pred_cos = output[0], output[1]
    angle = np.degrees(np.arctan2(pred_sin, pred_cos))
    return angle

# Map angle to gauge value
def map_angle_to_gauge_value(angle, min_value=0, max_value=100, min_angle=-90, max_angle=90):
    angle = max(min(angle, max_angle), min_angle)  # Clamp angle
    return min_value + (angle - min_angle) / (max_angle - min_angle) * (max_value - min_value)

# Full inference pipeline
def infer_gauge_value(image_path):
    # Step 1: Object detection
    min_value_box, max_value_box, needle_base_box, needle_tip_box, original_image = run_object_detection(image_path)

    # Step 2: Extract ROI (using needle tip and base)
    needle_tip_coords = get_coordinates_from_box(needle_tip_box, original_image.size)
    needle_base_coords = get_coordinates_from_box(needle_base_box, original_image.size)
    roi_image = crop_region(original_image, needle_base_coords, needle_tip_coords)

    # Step 3: Angle regression
    angle = run_angle_regression(roi_image)

    # Step 4: Map angle to gauge value
    gauge_value = map_angle_to_gauge_value(angle)

    return angle, gauge_value

# Example usage
if __name__ == "__main__":
    IMAGE_PATH = "test_image.jpg"  # Replace with your test image path
    predicted_angle, predicted_value = infer_gauge_value(IMAGE_PATH)
    print(f"Predicted Angle: {predicted_angle:.2f}°")
    print(f"Gauge Value: {predicted_value:.2f}")
