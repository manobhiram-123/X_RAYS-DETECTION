from tensorflow.keras.models import load_model
import tensorflow as tf
import numpy as np
import os

# -------------------------------
# Load trained VGG16 model
# -------------------------------
model_path = r'D:\X_rays_detection\cnn_model.keras' 
model = load_model(model_path)

# -------------------------------
# Path to test image
# -------------------------------
image_path = r'D:\X_rays_detection\chest-xray-pneumonia\chest_xray\test\NORMAL\NORMAL2-IM-0374-0001-0002.jpeg'

# -------------------------------
# Function to prepare the image
# -------------------------------
def prepare(image):
    img_size=100
    #img_array=cv2.imread(image,cv2.IMREAD_GRAYSCALE)
    img=tf.keras.preprocessing.image.load_img(image, color_mode='rgb', target_size=(img_size,img_size))
    new_array=tf.keras.preprocessing.image.img_to_array(img)

    return new_array.reshape(-1,img_size,img_size,3)

# -------------------------------
# Prepare the image
# -------------------------------
prepared_image = prepare(image_path)

# -------------------------------
# Predict
# -------------------------------
prediction = model.predict(prepared_image)

# -------------------------------
# Print prediction
# -------------------------------
print("Raw prediction (probability of PNEUMONIA):", prediction[0][0])
predicted_class = "PNEUMONIA" if prediction[0][0] > 0.5 else "NORMAL"
print("Predicted class:", predicted_class)
