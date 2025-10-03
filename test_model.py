# test_model.py (Final Version: Large Image Display & Detailed Log)
import cv2
import numpy as np
import tensorflow as tf
import os

# --- Configuration ---
MODEL_PATH = 'plant_disease_model.tflite'
CLASSES_PATH = 'class_names.txt'
IMAGE_FOLDER = 'test_images'
IMG_WIDTH, IMG_HEIGHT = 224, 224 # The size the model expects
DISPLAY_WIDTH, DISPLAY_HEIGHT = 800, 600 # The size of the output window

# --- Text Wrapping Function ---
def wrap_text(image, text, org, font=cv2.FONT_HERSHEY_SIMPLEX, font_scale=1, color=(0, 255, 0), thickness=2, max_width_offset=20):
    """Draws text on an image, automatically wrapping it to fit."""
    (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, thickness)
    max_width = image.shape[1] - org[0] - max_width_offset
    
    if text_width <= max_width:
        cv2.putText(image, text, org, font, font_scale, color, thickness)
        return

    words = text.split(' ')
    lines = []
    current_line = ""
    for word in words:
        test_line = f"{current_line} {word}".strip()
        (line_width, _), _ = cv2.getTextSize(test_line, font, font_scale, thickness)
        if line_width <= max_width:
            current_line = test_line
        else:
            lines.append(current_line)
            current_line = word
    lines.append(current_line)

    y = org[1]
    for line in lines:
        cv2.putText(image, line, (org[0], y), font, font_scale, color, thickness)
        y += text_height + 10

# --- Load the TFLite model ---
print("--- Initializing ---")
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
print("Model loaded successfully.")

# --- Load the class names ---
with open(CLASSES_PATH, 'r') as f:
    class_names = [line.strip() for line in f.readlines()]
print("Class names loaded.")

# --- Loop through all images ---
print(f"\n--- Starting batch test on folder '{IMAGE_FOLDER}' ---")
for image_file in os.listdir(IMAGE_FOLDER):
    image_path = os.path.join(IMAGE_FOLDER, image_file)

    if not image_file.lower().endswith(('.png', '.jpg', '.jpeg')):
        continue

    print(f"\nProcessing file: {image_file}")
    
    # --- Step 1: Loading Image ---
    img = cv2.imread(image_path)
    if img is None:
        print(f"   -> Warning: Could not read image. Skipping.")
        continue
    print("   -> Step 1: Image loaded successfully.")

    # --- Step 2: Preprocessing Image (MUST MATCH TRAINING) ---
    img_resized = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    input_data = np.expand_dims(img_rgb, axis=0).astype(np.float32) / 255.0
    print("   -> Step 2: Image preprocessed for model.")

    # --- Step 3: Running Inference ---
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])
    prediction = output_data[0]
    print("   -> Step 3: Model inference complete.")

    # --- Step 4: Interpreting Results ---
    predicted_class_index = np.argmax(prediction)
    predicted_class_name = class_names[predicted_class_index]
    confidence = prediction[predicted_class_index]
    print("   -> Step 4: Prediction interpreted.")

    # --- Final Output ---
    print("\n   --- Prediction Result ---")
    print(f"   Class: {predicted_class_name}")
    print(f"   Confidence: {confidence * 100:.2f}%")
    print("   -----------------------")

    # --- Display the image with the wrapped text prediction ---
    display_img = img.copy()
    prediction_text = f"{predicted_class_name} ({confidence*100:.2f}%)"
    wrap_text(display_img, prediction_text, org=(20, 40), font_scale=1.2, thickness=3)
    
    # Create a resizable window and display the larger image
    window_name = f"Prediction for {image_file}"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, DISPLAY_WIDTH, DISPLAY_HEIGHT)
    cv2.imshow(window_name, display_img)
    
    print("\n>>> Displaying image. Press any key on the image window to continue...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

print("\n--- Batch testing complete ---")