import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import io

# --- Configuration based on your notebook ---
IMAGE_SIZE = (128, 128) # from main.ipynb
CLASS_NAMES = ['Cat', 'Dog'] 
MODEL_PATH = "cats_dogs.h5"


@st.cache_resource
def load_classification_model():
    """Loads the Keras model and caches it."""
    try:
        # Load the Keras model
        model = load_model(MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"""
            Error loading the model. Please ensure the trained model is saved as:
            '{MODEL_PATH}' 
            in the same directory as this Streamlit app.
            (Keras load error: {e})
        """)
        return None

# Load the model once
model = load_classification_model()

# --- Streamlit UI ---
st.title("🐾 Cat and Dog Image Classifier")
st.markdown("Upload an image of a cat or dog to get a prediction.")

if model is not None:
    uploaded_file = st.file_uploader(
        "Choose an image...",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        # Display the uploaded image
        image = Image.open(uploaded_file)
        # 🌟 CORRECTED: Replaced use_column_width with use_container_width
        st.image(image, caption="Uploaded Image", use_container_width=True) 

        if st.button("Predict"):
            st.write("---")
            st.header("Prediction Result")

            with st.spinner('Analyzing image...'):
                try:
                    # 1. Preprocess the image
                    # Convert to RGB (in case of other formats like RGBA)
                    image = image.convert("RGB")
                    # Resize to the model's required input size (128, 128)
                    image = image.resize(IMAGE_SIZE)
                    
                    # Convert to numpy array
                    img_array = np.asarray(image)
                    
                    # 2. Normalize and Prepare for Model
                    # Normalize pixel values to 0-1
                    img_array = img_array / 255.0
                    
                    # Add a batch dimension (model expects a batch of images)
                    img_array = np.expand_dims(img_array, axis=0)
                    
                    # 3. Make Prediction
                    # The model outputs a single probability between 0 and 1
                    prediction = model.predict(img_array)
                    probability = prediction[0][0]

                    # 4. Interpret Result
                    # Assume 0 is Cat and 1 is Dog (based on typical folder/alphabetical order)
                    if probability < 0.5:
                        predicted_class_index = 0
                        confidence = 1.0 - probability
                    else:
                        predicted_class_index = 1
                        confidence = probability
                        
                    predicted_class = CLASS_NAMES[predicted_class_index]
                    
                    # 5. Display Result
                    st.success(f"**Predicted Class:** {predicted_class}")
                    st.metric(
                        label=f"Confidence for {predicted_class}",
                        value=f"{confidence * 100:.2f}%"
                    )
                    
                    st.balloons()
                    
                except Exception as e:
                    st.error(f"An error occurred during prediction: {e}")