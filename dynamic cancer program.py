
import numpy as np
from tensorflow.keras.applications import ResNet50 # type: ignore
from tensorflow.keras.applications.resnet50 import preprocess_input, decode_predictions # type: ignore
from tensorflow.keras.preprocessing import image # type: ignore

# Load pre-trained model
model = ResNet50(weights='imagenet')

# Function to load and preprocess the image
def load_and_preprocess_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    return img_array

# Prediction function
def predict_skin_cancer(img_path):
    img_array = load_and_preprocess_image(img_path)
    predictions = model.predict(img_array)
    decoded_predictions = decode_predictions(predictions, top=3)[0]

    return decoded_predictions

# Function to get cancer information
def get_cancer_info(prediction):
    cancer_type = prediction[1]
    if cancer_type in ["benign", "malignant"]:
        precautions = "Avoid prolonged sun exposure, use sunscreen, wear protective clothing."
        causes = "Exposure to UV radiation, genetic factors, weakened immune system."
        suggestions = "Regular skin checks, consult a dermatologist for suspicious moles or spots."

        return {
            "type": cancer_type,
            "precautions": precautions,
            "causes": causes,
            "suggestions": suggestions
        }
    else:
        return {
            "type": "Unknown",
            "precautions": "N/A",
            "causes": "N/A",
            "suggestions": "Consult a healthcare professional."
        }

# Main function
def main():
    img_path = input("Enter the path to the skin image: ")
    predictions = predict_skin_cancer(img_path)
    for pred in predictions:
        print(f"Predicted: {pred[1]}, Probability: {pred[2]:.2f}")

    cancer_info = get_cancer_info(predictions[0])
    print(f"Cancer Type: {cancer_info['type']}")
    print(f"Precautions: {cancer_info['precautions']}")
    print(f"Causes: {cancer_info['causes']}")
    print(f"Suggestions: {cancer_info['suggestions']}")

if __name__ == "__main__":
    main()


#equirements or dataset details.
