import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from PIL import Image

# Paths to the files
# Paths to the files
metadata_path = "C:\\Users\\AKARSH RAJ M H\\cancer project\\HAM10000_metadata.csv"
grayscale_8x8_path = "C:\\Users\\AKARSH RAJ M H\\cancer project\\hmnist_8_8_L.csv"
rgb_8x8_path = "C:\\Users\\AKARSH RAJ M H\\cancer project\\hmnist_8_8_RGB.csv"
grayscale_28x28_path = "C:\\Users\\AKARSH RAJ M H\\cancer project\\hmnist_28_28_L.csv"
rgb_28x28_path = "C:\\Users\\AKARSH RAJ M H\\cancer project\\hmnist_28_28_RGB.csv"

# Load the metadata
metadata = pd.read_csv(metadata_path)
print("Metadata:")
print(metadata.head())

# Function to preprocess dataset
def preprocess_dataset(file_path, image_size, color_mode):
    data = pd.read_csv(file_path)
    labels = data.iloc[:, -1].values  # Last column contains labels
    pixel_data = data.iloc[:, :-1].values
    if color_mode == 'grayscale':
        images = pixel_data.reshape(-1, image_size, image_size).astype('uint8')
    elif color_mode == 'rgb':
        images = pixel_data.reshape(-1, image_size, image_size, 3).astype('uint8')
    return images, labels

# Preprocess all datasets
grayscale_8x8_images, grayscale_8x8_labels = preprocess_dataset(grayscale_8x8_path, 8, 'grayscale')
rgb_8x8_images, rgb_8x8_labels = preprocess_dataset(rgb_8x8_path, 8, 'rgb')
grayscale_28x28_images, grayscale_28x28_labels = preprocess_dataset(grayscale_28x28_path, 28, 'grayscale')
rgb_28x28_images, rgb_28x28_labels = preprocess_dataset(rgb_28x28_path, 28, 'rgb')

# Function to save images (Optional)
def save_images(images, labels, output_dir, color_mode):
    os.makedirs(output_dir, exist_ok=True)
    for i, img in enumerate(images):
        if color_mode == 'grayscale':
            img_pil = Image.fromarray(img)
        elif color_mode == 'rgb':
            img_pil = Image.fromarray(img, 'RGB')
        img_pil.save(os.path.join(output_dir, f"img_{i}_label_{labels[i]}.png"))

# Save optional images
# Uncomment to save images for inspection
# save_images(grayscale_8x8_images, grayscale_8x8_labels, './output_images/grayscale_8x8/', 'grayscale')
# save_images(rgb_8x8_images, rgb_8x8_labels, './output_images/rgb_8x8/', 'rgb')
# save_images(grayscale_28x28_images, grayscale_28x28_labels, './output_images/grayscale_28x28/', 'grayscale')
# save_images(rgb_28x28_images, rgb_28x28_labels, './output_images/rgb_28x28/', 'rgb')

# Split datasets into train and test
def split_data(images, labels, test_size=0.2, random_state=42):
    return train_test_split(images, labels, test_size=test_size, random_state=random_state)

grayscale_8x8_train, grayscale_8x8_test, grayscale_8x8_y_train, grayscale_8x8_y_test = split_data(
    grayscale_8x8_images, grayscale_8x8_labels
)
rgb_8x8_train, rgb_8x8_test, rgb_8x8_y_train, rgb_8x8_y_test = split_data(
    rgb_8x8_images, rgb_8x8_labels
)
grayscale_28x28_train, grayscale_28x28_test, grayscale_28x28_y_train, grayscale_28x28_y_test = split_data(
    grayscale_28x28_images, grayscale_28x28_labels
)
rgb_28x28_train, rgb_28x28_test, rgb_28x28_y_train, rgb_28x28_y_test = split_data(
    rgb_28x28_images, rgb_28x28_labels
)

# Print summary of the splits
def print_split_summary(dataset_name, train_images, test_images, train_labels, test_labels):
    print(f"\nDataset: {dataset_name}")
    print(f"Train Shape: {train_images.shape}, Test Shape: {test_images.shape}")
    print(f"Train Labels: {np.unique(train_labels, return_counts=True)}")
    print(f"Test Labels: {np.unique(test_labels, return_counts=True)}")

print_split_summary("Grayscale 8x8", grayscale_8x8_train, grayscale_8x8_test, grayscale_8x8_y_train, grayscale_8x8_y_test)
print_split_summary("RGB 8x8", rgb_8x8_train, rgb_8x8_test, rgb_8x8_y_train, rgb_8x8_y_test)
print_split_summary("Grayscale 28x28", grayscale_28x28_train, grayscale_28x28_test, grayscale_28x28_y_train, grayscale_28x28_y_test)
print_split_summary("RGB 28x28", rgb_28x28_train, rgb_28x28_test, rgb_28x28_y_train, rgb_28x28_y_test)
