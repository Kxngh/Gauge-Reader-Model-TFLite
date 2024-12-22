import torch
import torchvision.transforms as T
import numpy as np
from PIL import Image
import tensorflow as tf

####################
# 1) Load Models
####################

# --- PyTorch Model (Object Detection) ---
# Option A: Directly load a scripted/traced model or state_dict
pt_model = torch.load("best.pt", map_location="cpu")  # or "cuda" if you have a GPU
pt_model.eval()

# Option B (If YOLOv5 and you have ultralytics installed):
# import torch
# pt_model = torch.hub.load('ultralytics/yolov5', 'custom', 
#                           path='best.pt', source='local')
# pt_model.eval()

# --- TensorFlow Lite Model (Angle Regression) ---
ANGLE_REGRESSION_MODEL_PATH = "final_angle_regression_model.tflite"
angle_interpreter = tf.lite.Interpreter(model_path=ANGLE_REGRESSION_MODEL_PATH)
angle_interpreter.allocate_tensors()
angle_input_details = angle_interpreter.get_input_details()
angle_output_details = angle_interpreter.get_output_details()

####################
# 2) Preprocessing
####################

def preprocess_image_for_pt(image_path, input_size=(640, 640)):
    """
    Example transform for a PyTorch model.
    Adjust to match whatever your .pt model expects.
    """
    img = Image.open(image_path).convert("RGB")
    # Resize or not, depending on your model
    transform = T.Compose([
        T.Resize(input_size),
        T.ToTensor(),        # Convert [0,255] to [0,1] and HWC -> CHW
    ])
    input_tensor = transform(img).unsqueeze(0)  # shape [1, 3, H, W]
    return input_tensor, img

####################
# 3) Object Detection (PyTorch)
####################

def run_object_detection_pt(image_path):
    """Run inference on the .pt model and parse the bounding boxes."""

    input_tensor, original_image = preprocess_image_for_pt(image_path, (640, 640))
    with torch.no_grad():
        # For a typical PyTorch model, run forward pass:
        outputs = pt_model(input_tensor)  
        # 'outputs' format depends on how your model is scripted.
        # If using YOLOv5, you'll get an array of [N, 6] or [N, 7] with coords, conf, class, etc.

    # Example parse (this depends entirely on your model's output):
    # Let's pretend outputs = [[x1, y1, x2, y2, conf, class_id], [...], ...]
    # If you're using YOLOv5, you might already get it in a structured format.
    # For demonstration, assume something like:
    detections = outputs[0].cpu().numpy()  # shape might be (N, 6)

    min_value_box = None
    max_value_box = None
    needle_base_box = None
    needle_tip_box = None

    # Suppose classes are:
    #   0 -> min_value, 1 -> max_value, 2 -> needle_base, 3 -> needle_tip
    for det in detections:
        x1, y1, x2, y2, conf, cls_id = det
        if conf < 0.5:  # confidence threshold
            continue
        cls_id = int(cls_id)
        if cls_id == 0:
            min_value_box = (x1, y1, x2, y2)
        elif cls_id == 1:
            max_value_box = (x1, y1, x2, y2)
        elif cls_id == 2:
            needle_base_box = (x1, y1, x2, y2)
        elif cls_id == 3:
            needle_tip_box = (x1, y1, x2, y2)

    return min_value_box, max_value_box, needle_base_box, needle_tip_box, original_image

####################
# 4) Crop Region
####################

def crop_region(image, box1, box2):
    """
    Example function to crop a region between two boxes.
    Each box is (x1, y1, x2, y2).
    We'll take the min/max of x1, x2 and y1, y2 to form a bounding rectangle.
    """
    x1, y1, x2, y2 = box1
    x3, y3, x4, y4 = box2
    xmin, xmax = min(x1, x3), max(x2, x4)
    ymin, ymax = min(y1, y3), max(y2, y4)
    return image.crop((xmin, ymin, xmax, ymax))

####################
# 5) Angle Regression (TFLite)
####################

def run_angle_regression_tflite(cropped_image):
    """
    Resize image to match TFLite model input, then run inference.
    """
    # E.g., your angle regression model might expect 224x224
    input_image = cropped_image.resize((224, 224))
    input_array = np.expand_dims(np.array(input_image, dtype=np.float32) / 255.0, axis=0)

    angle_interpreter.set_tensor(angle_input_details[0]['index'], input_array)
    angle_interpreter.invoke()

    output = angle_interpreter.get_tensor(angle_output_details[0]['index'])[0]  # e.g. [sin, cos]
    pred_sin, pred_cos = output[0], output[1]
    angle = np.degrees(np.arctan2(pred_sin, pred_cos))
    return angle

def map_angle_to_gauge_value(angle, min_value=0, max_value=100, min_angle=-90, max_angle=90):
    """
    Example mapping function from angle to gauge reading.
    """
    # Clamp angle
    angle = max(min(angle, max_angle), min_angle)
    # Linear map from [-90, 90] to [0, 100]
    return min_value + (angle - min_angle) / (max_angle - min_angle) * (max_value - min_value)

####################
# 6) Full Pipeline
####################

def infer_gauge_value(image_path):
    # --- Step 1: Object detection (PyTorch) ---
    min_box, max_box, base_box, tip_box, original_image = run_object_detection_pt(image_path)

    # Safety check
    if (min_box is None or max_box is None or 
        base_box is None or tip_box is None):
        print("Warning: One or more boxes not found.")
        # You could handle this case more gracefully in real code.
        return None, None

    # --- Step 2: Crop ROI between needle base and tip ---
    roi_image = crop_region(original_image, base_box, tip_box)

    # --- Step 3: Angle regression (TFLite) ---
    angle = run_angle_regression_tflite(roi_image)

    # --- Step 4: Map angle to gauge value ---
    gauge_value = map_angle_to_gauge_value(angle)
    return angle, gauge_value

####################
# 7) Example Usage
####################

if __name__ == "__main__":
    test_image = "test_image.jpg"
    angle_pred, value_pred = infer_gauge_value(test_image)
    if angle_pred is not None:
        print(f"Predicted Angle: {angle_pred:.2f}°")
        print(f"Gauge Value: {value_pred:.2f}")
