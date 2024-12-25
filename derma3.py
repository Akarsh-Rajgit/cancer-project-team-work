import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from PIL import Image

# Paths to the files
metadata_path = "C:\\Users\\AKARSH RAJ M H\\cancer project\\HAM10000_metadata.csv"
grayscale_8x8_path = "C:\\Users\\AKARSH RAJ M H\\cancer project\\hmnist_8_8_L.csv"
rgb_8x8_path = "C:\\Users\\AKARSH RAJ M H\\cancer project\\hmnist_8_8_RGB.csv"
grayscale_28x28_path = "C:\\Users\\AKARSH RAJ M H\\cancer project\\hmnist_28_28_L.csv"
rgb_28x28_path = "C:\\Users\\AKARSH RAJ M H\\cancer project\\hmnist_28_28_RGB.csv"

# Load datasets
metadata = pd.read_csv(metadata_path)
grayscale_8x8 = pd.read_csv(grayscale_8x8_path)
rgb_8x8 = pd.read_csv(rgb_8x8_path)
grayscale_28x28 = pd.read_csv(grayscale_28x28_path)
rgb_28x28 = pd.read_csv(rgb_28x28_path)

# Map dx to benign or malignant
dx_to_label = {
    'nv': 'benign',
    'mel': 'malignant',
    'bkl': 'benign',
    'bcc': 'malignant',
    'akiec': 'malignant',
    'vasc': 'benign',
    'df': 'benign'
}

# Add benign/malignant label to metadata
metadata['label'] = metadata['dx'].map(dx_to_label)

# Display metadata with labels
print(metadata.head())

# Function to process grayscale data
def process_grayscale(data, size):
    images = data.iloc[:, :-1].values.reshape(-1, int(np.sqrt(data.shape[1]-1)), int(np.sqrt(data.shape[1]-1))).astype('float32')
    images = np.array([np.array(Image.fromarray(img).resize(size)) for img in images])  # Resize to uniform size
    images /= 255.0  # Normalize pixel values to [0, 1]
    labels = data.iloc[:, -1].values
    return images, labels

# Function to process RGB data
def process_rgb(data, size):
    images = data.iloc[:, :-1].values.reshape(-1, int(np.sqrt((data.shape[1] - 1) // 3)), int(np.sqrt((data.shape[1] - 1) // 3)), 3).astype('uint8')
    images = np.array([np.array(Image.fromarray(img, 'RGB').resize(size)) for img in images])  # Resize to uniform size
    images = images.astype('float32')  # Convert to float32
    images = images.astype('float32')  # Convert to float32
    images /= 255.0  # Normalize pixel values to [0, 1]
    #images /= 255.0  # Normalize pixel values to [0, 1]
    labels = data.iloc[:, -1].values
    return images, labels

# Process all datasets
target_size = (64, 64)  # Resize all images to 64x64

grayscale_8x8_images, grayscale_8x8_labels = process_grayscale(grayscale_8x8, target_size)
rgb_8x8_images, rgb_8x8_labels = process_rgb(rgb_8x8, target_size)
grayscale_28x28_images, grayscale_28x28_labels = process_grayscale(grayscale_28x28, target_size)
rgb_28x28_images, rgb_28x28_labels = process_rgb(rgb_28x28, target_size)

# Split datasets into train/test
def split_data(images, labels, test_size=0.2):
    return train_test_split(images, labels, test_size=test_size, random_state=42)

g8_train, g8_test, g8_y_train, g8_y_test = split_data(grayscale_8x8_images, grayscale_8x8_labels)
rgb8_train, rgb8_test, rgb8_y_train, rgb8_y_test = split_data(rgb_8x8_images, rgb_8x8_labels)
g28_train, g28_test, g28_y_train, g28_y_test = split_data(grayscale_28x28_images, grayscale_28x28_labels)
rgb28_train, rgb28_test, rgb28_y_train, rgb28_y_test = split_data(rgb_28x28_images, rgb_28x28_labels)

# Output Shapes and Labels
print("Grayscale 8x8 - Train:", g8_train.shape, ", Test:", g8_test.shape)
print("RGB 8x8 - Train:", rgb8_train.shape, ", Test:", rgb8_test.shape)
print("Grayscale 28x28 - Train:", g28_train.shape, ", Test:", g28_test.shape)
print("RGB 28x28 - Train:", rgb28_train.shape, ", Test:", rgb28_test.shape)

# Save the processed datasets (Optional)
np.savez('./processed_grayscale_8x8.npz', X_train=g8_train, X_test=g8_test, y_train=g8_y_train, y_test=g8_y_test)
np.savez('./processed_rgb_8x8.npz', X_train=rgb8_train, X_test=rgb8_test, y_train=rgb8_y_train, y_test=rgb8_y_test)
np.savez('./processed_grayscale_28x28.npz', X_train=g28_train, X_test=g28_test, y_train=g28_y_train, y_test=g28_y_test)
np.savez('./processed_rgb_28x28.npz', X_train=rgb28_train, X_test=rgb28_test, y_train=rgb28_y_train, y_test=rgb28_y_test)