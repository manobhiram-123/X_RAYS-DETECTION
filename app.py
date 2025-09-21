import streamlit as st
from tensorflow.keras.models import load_model
import tensorflow as tf
import numpy as np
from PIL import Image

# -------------------------------
# Load trained VGG16 model
# -------------------------------
MODEL_PATH = r'D:\X_rays_detection\cnn_model.keras'  # replace with your model path
model = load_model(MODEL_PATH)
categories = ["NORMAL", "PNEUMONIA"]

# -------------------------------
# Function to prepare image
# -------------------------------
def prepare_image(image, img_size=100):
    """
    Resize, convert to array, normalize, and add batch dimension.
    """
    img = image.resize((img_size, img_size))
    img_array = np.array(img)

    # Ensure RGB
    if img_array.shape[-1] == 1:
        img_array = np.stack([img_array]*3, axis=-1)

    img_array = img_array / 255.0
    return np.expand_dims(img_array, axis=0)

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("Chest X-ray Pneumonia Detection")
st.write("Upload a chest X-ray image in JPEG format, then click 'Predict' to see the results.")

uploaded_file = st.file_uploader(
    "Choose a JPEG X-ray image", type=["jpg", "jpeg"]
)

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert('RGB')
    st.image(img, caption="Uploaded Image", use_container_width=True)

    if st.button("Predict"):
        prepared_img = prepare_image(img)
        prediction = model.predict(prepared_img)
        prob = float(prediction[0][0])   # convert to percentage

        # Determine class
        label = categories[1] if prob > 0.5 else categories[0]

        # Display results
        st.write(f"**Predicted Class:** {label}")
        st.write(f"**Confidence:** {prob:.2f}%")
