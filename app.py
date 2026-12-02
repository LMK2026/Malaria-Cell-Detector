import streamlit as st
import tensorflow as tf
import numpy as np
import matplotlib  # <--- ADDED
from PIL import Image

# Set page configuration
st.set_page_config(page_title="Malaria Cell Detector", layout="centered")

# Header
st.title("Malaria Cell Detector")
st.markdown("""
This application uses a Convolutional Neural Network (CNN) to analyze microscopic images of red blood cells. 
It classifies the cells as either **Parasitized (Infected)** or **Uninfected (Healthy)**.
""")

# Load the model (cached to improve performance)
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("malariadetector.keras", compile=False)

model = load_model()

# --- ADDED: Grad-CAM Heatmap Functions ---
def make_gradcam_heatmap(img_array, model):
    last_conv_layer = None
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_layer = layer
            break

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[last_conv_layer.output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        # Since <= 0.5 means Parasitized, negate prediction so heatmap highlights parasite features
        parasitized_score = 1.0 - predictions[:, 0]

    grads = tape.gradient(parasitized_score, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()

def overlay_heatmap(original_pil_img, heatmap, alpha=0.4):
    heatmap_uint8 = np.uint8(255 * heatmap)
    jet = matplotlib.colormaps["jet"]
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap_uint8]

    jet_img = Image.fromarray(np.uint8(jet_heatmap * 255)).resize(original_pil_img.size)
    return Image.blend(original_pil_img.convert("RGB"), jet_img, alpha=alpha)
# ------------------------------------------

# File uploader
uploaded_file = st.file_uploader("Upload a blood cell image (JPG or PNG)", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Create two columns for layout
    col1, col2 = st.columns([1, 1])
    
    image = Image.open(uploaded_file).convert("RGB")  # <--- UPDATED: ensures 3 RGB channels
    
    with col1:
        st.image(image, caption="Uploaded Image", use_column_width=True)
        
    with col2:
        st.write("### Analysis Result")
        with st.spinner("Analyzing image..."):
            # Preprocess the image to match model input (128x128)
            img = image.resize((128, 128))
            img_array = np.array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            
            # Make prediction
            prediction = model.predict(img_array)[0][0]
            
            # Output logic (Assuming > 0.5 is Uninfected)
            if prediction > 0.5:
                confidence = prediction * 100
                st.success("**Classification: Uninfected (Healthy)**")
                st.write(f"Confidence Score: {confidence:.2f}%")
            else:
                confidence = (1 - prediction) * 100
                st.error("**Classification: Parasitized (Infected)**")
                st.write(f"Confidence Score: {confidence:.2f}%")
            
            # --- ADDED: Display Grad-CAM Heatmap ---
            heatmap = make_gradcam_heatmap(img_array, model)
            gradcam_img = overlay_heatmap(image, heatmap)
            st.image(gradcam_img, caption="Grad-CAM AI Focus Map", use_column_width=True)
            # ---------------------------------------

# Footer disclaimer
st.markdown("---")
st.caption("Disclaimer: This model is for educational and research purposes only and is not intended for clinical diagnosis.")
