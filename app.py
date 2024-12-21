import streamlit as st
import numpy as np
from PIL import Image
import tflite_runtime.interpreter as tflite

# Load TFLite model
@st.cache_resource  # Cache the interpreter to avoid reloading on every interaction
def load_model(model_path):
    interpreter = tflite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter

# Preprocess input image to match the model's requirements
def preprocess_image(image, input_details):
    input_shape = input_details[0]['shape']
    target_size = (input_shape[1], input_shape[2])

    # Resize image
    image = image.resize(target_size)

    # Convert image to numpy array
    input_data = np.expand_dims(image, axis=0)  # Add batch dimension
    input_data = np.array(input_data, dtype=input_details[0]['dtype'])

    # Normalize the image if necessary (assuming [0, 255] -> [0, 1])
    if input_details[0]['dtype'] == np.float32:
        input_data = input_data / 255.0

    return input_data

# Perform inference
def run_inference(interpreter, input_data):
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Set input tensor
    interpreter.set_tensor(input_details[0]['index'], input_data)

    # Run inference
    interpreter.invoke()

    # Get output tensor
    output_data = interpreter.get_tensor(output_details[0]['index'])
    return output_data

# Streamlit UI
st.title("TFLite Model Inference")

# File uploader for model
model_file = st.file_uploader("Upload your TFLite model", type=["tflite"])

# File uploader for input image
image_file = st.file_uploader("Upload an image for inference", type=["jpg", "png", "jpeg"])

if model_file and image_file:
    st.write("Processing...")

    # Load the TFLite model
    interpreter = load_model(model_file)

    # Load and preprocess the image
    image = Image.open(image_file).convert("RGB")
    input_details = interpreter.get_input_details()
    input_data = preprocess_image(image, input_details)

    # Run inference
    output_data = run_inference(interpreter, input_data)

    # Display results
    st.image(image, caption="Uploaded Image", use_column_width=True)
    st.write("Model Output:", output_data)

    # Optional: Process output for specific tasks (e.g., classification)
    if len(output_data.shape) == 2 and output_data.shape[1] > 1:  # Probabilities for classification
        predicted_class = np.argmax(output_data)
        st.write("Predicted Class:", predicted_class)
    else:
        st.write("Raw Output:", output_data)

elif not model_file:
    st.warning("Please upload a TFLite model.")

elif not image_file:
    st.warning("Please upload an image.")
