import os
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
import matplotlib.pyplot as plt


###############################################################################
# 1. CREATE DATASET WITH SINE/COSINE REPRESENTATION
###############################################################################
def create_dataset_with_sine_cosine(df, images_dir, img_size=224, batch_size=32, shuffle=True, augment=False):
    """
    Creates a tf.data.Dataset that predicts sine and cosine of angles instead of raw angles.

    Args:
        df (pd.DataFrame): Must contain columns ['filename', 'angle'].
        images_dir (str): Path to folder containing images.
        img_size (int): Desired width/height for model input.
        batch_size (int): Dataset batch size.
        shuffle (bool): Whether to shuffle the dataset.
        augment (bool): Whether to apply data augmentation.

    Returns:
        tf.data.Dataset: Yields (tensor, [sin(angle), cos(angle)]) pairs.
    """
    filenames = df["filename"].values
    angles = df["angle"].values

    def _parse_image_and_angle(filename, angle):
        filename_str = filename.numpy().decode("utf-8")
        img_path = os.path.join(images_dir, filename_str)

        # Load the image
        img = Image.open(img_path).convert("RGB")
        img = img.resize((img_size, img_size))
        img_array = np.array(img, dtype=np.float32) / 255.0

        # Calculate sine and cosine of the angle
        angle_rad = np.radians(angle.numpy())
        sin_angle = np.sin(angle_rad)
        cos_angle = np.cos(angle_rad)

        return img_array, np.array([sin_angle, cos_angle], dtype=np.float32)

    def _process(filename, angle):
        img_tensor, angle_tensor = tf.py_function(
            func=_parse_image_and_angle,
            inp=[filename, angle],
            Tout=[tf.float32, tf.float32]
        )
        img_tensor.set_shape((img_size, img_size, 3))
        angle_tensor.set_shape((2,))  # [sin(angle), cos(angle)]
        return img_tensor, angle_tensor

    dataset = tf.data.Dataset.from_tensor_slices((filenames, angles))
    dataset = dataset.map(_process, num_parallel_calls=tf.data.AUTOTUNE)

    if augment:
        def _augment(image, angles):
            image = tf.image.random_flip_left_right(image)
            image = tf.image.random_brightness(image, max_delta=0.1)
            return image, angles

        dataset = dataset.map(_augment, num_parallel_calls=tf.data.AUTOTUNE)

    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(df))

    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset


###############################################################################
# 2. TRAINING THE ANGLE REGRESSION MODEL WITH NEW BACKBONE
###############################################################################
if __name__ == "__main__":
    # Paths to CSVs and images
    TRAIN_CSV = r"C:\Users\sskin\Desktop\Assignment-\yolo_dataset\train_angles.csv"
    VAL_CSV = r"C:\Users\sskin\Desktop\Assignment-\yolo_dataset\valid_angles.csv"
    TEST_CSV = r"C:\Users\sskin\Desktop\Assignment-\yolo_dataset\test_angles.csv"
    TRAIN_IMAGES_DIR = r"C:\Users\sskin\Desktop\Assignment-\yolo_dataset\train\images"
    VAL_IMAGES_DIR = r"C:\Users\sskin\Desktop\Assignment-\yolo_dataset\valid\images"
    TEST_IMAGES_DIR = r"C:\Users\sskin\Desktop\Assignment-\yolo_dataset\test\images"

    # Load CSVs
    train_df = pd.read_csv(TRAIN_CSV).dropna(subset=["angle"])
    val_df = pd.read_csv(VAL_CSV).dropna(subset=["angle"])
    test_df = pd.read_csv(TEST_CSV).dropna(subset=["angle"])

    # Create datasets
    train_ds = create_dataset_with_sine_cosine(train_df, TRAIN_IMAGES_DIR, augment=True)
    val_ds = create_dataset_with_sine_cosine(val_df, VAL_IMAGES_DIR, augment=False)
    test_ds = create_dataset_with_sine_cosine(test_df, TEST_IMAGES_DIR, augment=False)

    # EfficientNetB0 as the backbone
    base_model = tf.keras.applications.EfficientNetB0(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )

    base_model.trainable = False  # Phase 1: Freeze backbone

    model = tf.keras.Sequential([
        base_model,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(2, activation="linear")  # Predict [sin(angle), cos(angle)]
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=[tf.keras.metrics.MeanAbsoluteError()]
    )

    # Phase 1: Train with frozen backbone
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=5,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)]
    )

    # Fine-tuning: Unfreeze some backbone layers
    base_model.trainable = True
    for layer in base_model.layers[:100]:  # Freeze the first 100 layers
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),  # Lower LR for fine-tuning
        loss="mse",
        metrics=[tf.keras.metrics.MeanAbsoluteError()]
    )

    history_ft = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=15,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2)
        ]
    )

    # Evaluate on the test set
    test_loss, test_mae = model.evaluate(test_ds)
    print(f"Test MSE: {test_loss:.3f}, Test MAE: {test_mae:.3f}")

    # Save the fine-tuned model
    model.save("angle_regression_sin_cos_model")
    converter = tf.lite.TFLiteConverter.from_saved_model("angle_regression_sin_cos_model")
    tflite_model = converter.convert()
    with open("angle_regression_sin_cos_model.tflite", "wb") as f:
        f.write(tflite_model)
    print("Saved TFLite model.")

    # Quick inference test
    sample_row = test_df.iloc[0]
    sample_filename = sample_row["filename"]
    true_angle = sample_row["angle"]

    # Load TFLite model
    interpreter = tf.lite.Interpreter(model_path="angle_regression_sin_cos_model.tflite")
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Preprocess sample image
    img_path = os.path.join(TEST_IMAGES_DIR, sample_filename)
    sample_img = Image.open(img_path).convert("RGB")
    sample_img = sample_img.resize((224, 224))
    sample_arr = np.array(sample_img, dtype=np.float32) / 255.0
    sample_arr = np.expand_dims(sample_arr, axis=0)

    # Predict sine and cosine
    interpreter.set_tensor(input_details[0]["index"], sample_arr)
    interpreter.invoke()
    pred_sin_cos = interpreter.get_tensor(output_details[0]["index"])[0]
    pred_angle = np.degrees(np.arctan2(pred_sin_cos[0], pred_sin_cos[1]))

    print(f"True Angle: {true_angle:.2f}, Predicted Angle: {pred_angle:.2f}")


# Save the TensorFlow model
model.save("final_angle_regression_model")

# Convert and save as TFLite model
converter = tf.lite.TFLiteConverter.from_saved_model("final_angle_regression_model")
converter.optimizations = [tf.lite.Optimize.DEFAULT]  # Optional optimization
tflite_model = converter.convert()

with open("final_angle_regression_model.tflite", "wb") as f:
    f.write(tflite_model)

print("Final TFLite model saved.")
