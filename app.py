from pathlib import Path

import matplotlib
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Malaria Cell Detector", layout="centered")

st.title("Malaria Cell Detector")
st.markdown(
    """
    This application uses a Convolutional Neural Network (CNN) to analyze
    microscopic images of red blood cells. It classifies them as
    **Parasitized (Infected)** or **Uninfected (Healthy)**.
    """
)

MODEL_PATH = Path(__file__).parent / "malaria_detector.keras"


@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}. "
            "Add the trained model file to the repository."
        )

    if MODEL_PATH.stat().st_size < 1000:
        raise ValueError(
            f"{MODEL_PATH.name} appears to be empty or is a placeholder."
        )

    return tf.keras.models.load_model(MODEL_PATH, compile=False)


try:
    model = load_model()
except Exception as exc:
    st.error(f"Could not load the trained model: {exc}")
    st.stop()


def make_gradcam_heatmap(img_array, keras_model):
    """Create a Grad-CAM heatmap for the model's sigmoid output."""
    last_conv_idx = next(
        (
            i
            for i, layer in enumerate(keras_model.layers)
            if isinstance(layer, tf.keras.layers.Conv2D)
        ),
        None,
    )

    if last_conv_idx is None:
        raise ValueError("No Conv2D layer was found, so Grad-CAM is unavailable.")

    x = tf.convert_to_tensor(img_array, dtype=tf.float32)

    with tf.GradientTape() as tape:
        for layer in keras_model.layers[: last_conv_idx + 1]:
            x = layer(x, training=False)
        conv_outputs = x
        tape.watch(conv_outputs)

        for layer in keras_model.layers[last_conv_idx + 1 :]:
            x = layer(x, training=False)

        # Reverses Sigmoid saturation so 99.99% confident predictions still produce strong gradients
        clipped = tf.clip_by_value(x[:, 0], 1e-7, 1.0 - 1e-7)
        parasitized_score = -tf.math.log(clipped / (1.0 - clipped))

    grads = tf.abs(tape.gradient(parasitized_score, conv_outputs))
    if grads is None:
        raise ValueError("Could not calculate gradients for the Grad-CAM heatmap.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.squeeze(conv_outputs @ pooled_grads[..., tf.newaxis])
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy()


def overlay_heatmap(original_image, heatmap, alpha=0.4):
    heatmap_uint8 = np.uint8(255 * heatmap)
    jet = matplotlib.colormaps["jet"]
    jet_colors = jet(np.arange(256))[:, :3]
    colored_heatmap = jet_colors[heatmap_uint8]

    heatmap_image = Image.fromarray(
        np.uint8(colored_heatmap * 255)
    ).resize(original_image.size)

    return Image.blend(
        original_image.convert("RGB"),
        heatmap_image,
        alpha=alpha,
    )

st.sidebar.header("Clinical Screening Settings")
parasite_threshold = st.sidebar.slider(
    "Infection Sensitivity Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.30,  # Default 0.30 to prioritize Recall (catch borderline infections!)
    step=0.05,
    help="Lower values flag borderline cases as Parasitized to minimize False Negatives."
)

uploaded_file = st.file_uploader(
    "Upload a blood cell image (JPG or PNG)",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
    except Exception as exc:
        st.error(f"Could not open that image: {exc}")
        st.stop()

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True,
        )

    with col2:
        st.write("### Analysis Result")

        with st.spinner("Analyzing image..."):
            # This produces exactly one 128x128 RGB image:
            # (1, 128, 128, 3)
            resized_image = image.resize(
                (128, 128),
                Image.Resampling.BILINEAR,
            )
            img_array = np.asarray(
                resized_image,
                dtype=np.float32,
                )[np.newaxis, ...]

            expected_shape = tuple(model.input_shape[1:])
            actual_shape = tuple(img_array.shape[1:])

            if actual_shape != expected_shape:
                st.error(
                    f"Model expects {expected_shape}, "
                    f"but the app prepared {actual_shape}."
                )
                st.stop()

            try:
                prediction = float(
                    model.predict(img_array, verbose=0)[0][0]
                )
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
                st.stop()

            parasite_prob = 1.0 - prediction

            if parasite_prob >= parasite_threshold:
                confidence = parasite_prob * 100
                st.error("**Classification: Parasitized (Infected)**")
            else:
                confidence = prediction * 100
                st.success("**Classification: Uninfected (Healthy)**")

            st.write(f"Confidence score: {confidence:.2f}%")
            st.caption(f"Parasite probability: {parasite_prob*100:.1f}% (Threshold: {parasite_threshold*100:.0f}%)")

            try:
                heatmap = make_gradcam_heatmap(img_array, model)
                gradcam_image = overlay_heatmap(image, heatmap)
                st.image(
                    gradcam_image,
                    caption="Grad-CAM AI Focus Map",
                    use_container_width=True,
                )
            except Exception as exc:
                st.warning(
                    f"Could not create the Grad-CAM heatmap: {exc}"
                )

st.markdown("---")
st.caption(
    "Disclaimer: This model is for educational and research purposes only "
    "and is not intended for clinical diagnosis."
)
