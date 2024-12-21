#Gauge Reader: End-to-End Solution for Analog Gauge Interpretation
Objective
This project provides an end-to-end solution for detecting and interpreting analog gauges. It leverages two TensorFlow Lite models:

Object Detection Model (best.tflite): Detects key features like min/max values, needle base, and needle tip positions.
Angle Regression Model (final_angle_regression_model.tflite): Predicts the angle of the needle and maps it to the gauge value.


Project Structure

GaugeReader/
├── models/
│   ├── best.tflite                    # Object detection model
│   └── final_angle_regression_model.tflite  # Angle regression model
├── test_images/
│   └── image_01.jpg                   # Sample test images
├── inference/
│   └── inference_pipeline.py          # Main inference script
├── README.md                          # Project documentation
└── results.csv                        # Results from testing (optional)


#Requirements
Python Libraries:

tensorflow
Pillow
numpy
Environment Setup:

Install dependencies:
pip install tensorflow pillow numpy

System Requirements:
Tested on Python 3.7+ with TensorFlow Lite Interpreter.

How to Run
Place Models:

Ensure the best.tflite and final_angle_regression_model.tflite files are in the models/ folder.
Prepare Test Images:

Add your test images to the test_images/ folder.
Run Inference:

Open a terminal and navigate to the project directory.

Run the script:
python inference/inference_pipeline.py
Update the IMAGE_PATH variable in the script to specify the test image.
Outputs:

The predicted angle and gauge value will be displayed in the terminal.
How It Works
Object Detection:

Detects bounding boxes for:
Needle tip and base.
Min and max value markers.
These detections help localize key parts of the gauge.
Angle Regression:

Takes a cropped region of the gauge (based on needle tip and base) as input.
Predicts the needle's angle using sine and cosine values.
Mapping Angle to Gauge Value:

Converts the predicted angle to a gauge value using:

gauge_value = min_value + (angle - min_angle) / (max_angle - min_angle) * (max_value - min_value)
Testing and Results
Validation Metrics:

Mean Angle Error (MAE): XX° (replace XX with actual result)
Test Images: X images tested with an average gauge value error of XX% (if applicable).
Example Output:


Test Image: image_01.jpg
Predicted Angle: 45.32°
Predicted Gauge Value: 67.89
Known Issues
The object detection model may struggle with:
Poor lighting or occluded needles.
Reflections on the gauge surface.
Angle regression assumes a linear mapping of the angle to gauge value. Non-linear gauges may require additional calibration.
Future Enhancements
Add support for real-time video processing.
Develop a mobile or web app interface for easier testing.
Improve performance on non-standard gauge designs.
