# cluster_images.py (Automated for all diseases)
import os
import cv2
import numpy as np
import tensorflow as tf
from sklearn.cluster import KMeans
from shutil import move, copy

# --- Configuration ---
# The main directory where your class folders are
DATASET_DIR = 'dataset'

# The main directory where new cluster folders will be created
OUTPUT_DIR = 'clustered_output'

# The number of clusters you want to create (e.g., 3 for low, medium, high)
NUM_CLUSTERS = 3

# The image size expected by the model
IMG_WIDTH, IMG_HEIGHT = 224, 224

# --- 1. Load Pre-trained Model for Feature Extraction ---
print("Loading pre-trained MobileNetV2 model...")
base_model = tf.keras.applications.MobileNetV2(weights='imagenet', include_top=False, input_shape=(IMG_WIDTH, IMG_HEIGHT, 3), pooling='avg')

# --- 2. Function to Preprocess and Extract Features ---
def extract_features(image_path):
    """Loads an image, preprocesses it, and extracts its features using the model."""
    img = cv2.imread(image_path)
    if img is None: return None
    
    img_resized = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_expanded = np.expand_dims(img_rgb, axis=0)
    img_preprocessed = tf.keras.applications.mobilenet_v2.preprocess_input(img_expanded)
    
    features = base_model.predict(img_preprocessed, verbose=0)
    return features.flatten()

# --- 3. Get all disease folders and loop through them ---
all_disease_folders = [d for d in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, d))]

for disease_folder in all_disease_folders:
    # Skip the healthy class, as it has no severity
    if 'healthy' in disease_folder.lower():
        print(f"\nSkipping healthy class: {disease_folder}")
        continue

    source_folder_path = os.path.join(DATASET_DIR, disease_folder)
    disease_output_dir = os.path.join(OUTPUT_DIR, disease_folder)
    
    print(f"\n--- Processing disease: {disease_folder} ---")
    
    all_features = []
    image_paths = []
    
    image_files = [f for f in os.listdir(source_folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    for i, image_file in enumerate(image_files):
        path = os.path.join(source_folder_path, image_file)
        features = extract_features(path)
        if features is not None:
            all_features.append(features)
            image_paths.append(path)
            if (i + 1) % 50 == 0:
                print(f"  Processed {i + 1}/{len(image_files)} images...")
    
    print(f"Successfully extracted features from {len(all_features)} images.")

    # --- 4. Run K-Means Clustering for the current disease ---
    if len(all_features) >= NUM_CLUSTERS:
        print(f"  Running K-Means clustering to create {NUM_CLUSTERS} clusters...")
        kmeans = KMeans(n_clusters=NUM_CLUSTERS, random_state=42, n_init=10)
        kmeans.fit(all_features)
        labels = kmeans.labels_
        print("  Clustering complete.")

        # --- 5. Move Images into corresponding cluster folders ---
        print("  Moving images into new cluster folders...")
        for i in range(len(image_paths)):
            cluster_label = labels[i]
            cluster_folder_path = os.path.join(disease_output_dir, f'cluster_{cluster_label}')
            
            if not os.path.exists(cluster_folder_path):
                os.makedirs(cluster_folder_path)
            
            # Use copy instead of move to keep original dataset intact
            copy(image_paths[i], cluster_folder_path)
            
        print(f"  Finished processing for {disease_folder}.")
    else:
        print("  Not enough images to perform clustering. Skipping.")

print(f"\n--- All diseases processed! ---")
print(f"Please review the subfolders inside the '{OUTPUT_DIR}' directory.")