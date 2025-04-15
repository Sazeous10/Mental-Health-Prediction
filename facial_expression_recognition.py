import cv2
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
import os

# Define Paths
TRAIN_DIR = "train"
TEST_DIR = "test"
MODEL_PATH = "facial_expression_model.h5"
CAPTURED_IMG_PATH = "captured_image.jpg"

# Image Dimensions
IMG_HEIGHT, IMG_WIDTH = 224, 224
BATCH_SIZE = 32

# Data Augmentation
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode="nearest",
)

test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

# Load training and validation data
train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR, target_size=(IMG_HEIGHT, IMG_WIDTH), batch_size=BATCH_SIZE, class_mode="categorical"
)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR, target_size=(IMG_HEIGHT, IMG_WIDTH), batch_size=BATCH_SIZE, class_mode="categorical"
)

# Load pre-trained VGG16 model (without the top layers)
from tensorflow.keras.models import load_model

# Load the trained model
model = load_model('facial_expression_label_model5.h5')

#Prediction
def detect_and_predict():
    import cv2
    import numpy as np
    from tensorflow.keras.preprocessing import image
    from tensorflow.keras.models import load_model

    # Load Haar Cascade for face detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # Define expected image size for the model
    img_size = 224  # ✅ Change from 150 to 224

    # Load the captured image
    captured_img_path = "captured_image.jpg"
    img = cv2.imread(captured_img_path)

    # Check if the image was loaded successfully
    if img is None:
        print(f"⚠️ Error: Unable to load image from {captured_img_path}. Please check the file path.")
    else:
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(30, 30))

        if len(faces) == 0:
            print("⚠️ No face detected.")
        else:
            for (x, y, w, h) in faces:
                face_img = img[y:y+h, x:x+w]  # Extract the face region from the original image

                # ✅ **Preprocess the face image (Resize to 224x224)**
                def preprocess_face(face_img, target_size=(224, 224)):  # ✅ Change to (224, 224)
                    face_img = cv2.resize(face_img, target_size)  # Resize to match model input size
                    if len(face_img.shape) == 2:  # If grayscale (1 channel), convert to RGB (3 channels)
                        face_img = cv2.cvtColor(face_img, cv2.COLOR_GRAY2RGB)
                    face_img = image.img_to_array(face_img)
                    face_img = np.expand_dims(face_img, axis=0)  # Add batch dimension
                    face_img /= 255.0  # Normalize to [0, 1]
                    return face_img

                face_img = preprocess_face(face_img)

                # ✅ **Predict facial expression**
                def predict_expression(face_img):
                    predictions = model.predict(face_img)
                    predicted_class = np.argmax(predictions, axis=1)
                    class_labels = list(train_generator.class_indices.keys())  # Ensure class mapping is correct
                    return class_labels[predicted_class[0]]

                expression = predict_expression(face_img)
                print(f"✅ Predicted Expression: {expression}")

    return expression

#LIME Explaination

def lime_explaination():
    import numpy as np
    import matplotlib.pyplot as plt
    import cv2
    from lime import lime_image
    from skimage.segmentation import mark_boundaries
    from tensorflow.keras.applications.vgg16 import preprocess_input

    # 🔹 Load an image from file
    captured_img_path = "captured_image.jpg"

    # Load the image using OpenCV
    img = cv2.imread(captured_img_path)
    if img is None:
        raise FileNotFoundError(f"⚠️ Error: Unable to load image from {captured_img_path}. Check the file path.")

    # Resize and preprocess the image
    img = cv2.resize(img, (224, 224))  # Match VGG16 input size
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert from BGR to RGB
    img = img.astype("float32") / 255.0  # Normalize to [0,1]

    # Define a function that returns probability predictions
    def model_predict(images):
        images = np.array(images)  # Ensure the input is a NumPy array
        images = preprocess_input(images)  # Normalize for VGG16
        preds = model.predict(images)  # Get model outputs (logits)
        return preds  # LIME expects probabilities (softmax is already in the model)

    # Initialize LIME explainer
    explainer = lime_image.LimeImageExplainer()

    # Explain a single prediction
    explanation = explainer.explain_instance(
        img.astype('double'),  # Convert to double for LIME compatibility
        model_predict,
        top_labels=1,
        hide_color=0,
        num_samples=200  # Number of perturbations
    )


    # Get the modified image and mask
    temp, mask = explanation.get_image_and_mask(
        explanation.top_labels[0],
        positive_only=False,
        num_features=10,
        hide_rest=False
    )

    # Create figure and store it in a variable
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(mark_boundaries(temp, mask))
    ax.set_title("LIME Explanation (Positive & Negative)")
    ax.axis("off")
    
    plt.tight_layout()
    return fig