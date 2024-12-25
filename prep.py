from tensorflow.keras.utils import to_categorical

# Assuming `grayscale_28x28_train` and `grayscale_28x28_y_train` are preprocessed
X_train = grayscale_28x28_train / 255.0  # Normalize pixel values
X_test = grayscale_28x28_test / 255.0
y_train = grayscale_28x28_y_train
y_test = grayscale_28x28_y_test
