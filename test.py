import cv2
import numpy as np
from tflite_runtime.interpreter import Interpreter  # NOTE: no 'import tensorflow as tf' here

# 1. Load your TFLite model with tflite_runtime
interpreter = Interpreter(model_path=r"C:\Users\sskin\Desktop\Gauge-Reader-Model-TFLite\yolov5\runs\train\gauge_reading_model7\weights\best-fp16.tflite")
interpreter.allocate_tensors()

# 2. Get input/output details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
print("Input details:", input_details)
print("Output details:", output_details)

# 3. Prepare an input image
#    Adjust this part based on your model’s required input size and preprocessing
img_path = "test_image.jpg"
img = cv2.imread(img_path)
img_resized = cv2.resize(img, (640, 640))  # example size
img_resized = img_resized.astype(np.float32) / 255.0
img_resized = np.expand_dims(img_resized, axis=0)  # shape: [1, 640, 640, 3]

# 4. Set input tensor
interpreter.set_tensor(input_details[0]['index'], img_resized)

# 5. Inference
interpreter.invoke()

# 6. Retrieve output
#    The shape and meaning of outputs vary depending on your model (detection vs. classification, etc.)
#    For YOLO-like detection models, you may have multiple outputs for boxes, scores, classes, etc.
boxes = interpreter.get_tensor(output_details[0]['index'])  # example
scores = interpreter.get_tensor(output_details[1]['index'])
classes = interpreter.get_tensor(output_details[2]['index'])
num_detections = interpreter.get_tensor(output_details[3]['index'])

print("Boxes:", boxes)
print("Scores:", scores)
print("Classes:", classes)
print("Num detections:", num_detections)
