# ------------------------- #
# 🦠 Malaria Detection App
# Developed by Nextide Solutions
# ------------------------- #

import os
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import time

# ⚙️ Environment Config
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ------------------------- #
# 🧭 Page Configuration
# ------------------------- #
st.set_page_config(page_title="🦠 Malaria Detection", page_icon="🧠", layout="wide")

# ------------------------- #
# 🎨 Custom Styling
# ------------------------- #
st.markdown("""
<style>
    .main {
        background: linear-gradient(135deg, #f3e5f5 0%, #e1f5fe 100%);
        color: #2c3e50;
        font-family: 'Inter', sans-serif;
    }

    h1 {
        text-align: center;
        font-size: 40px;
        font-weight: 800;
        color: #1a237e;
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 15px;
    }

    h3 {
        text-align: center;
        color: #3949ab;
        font-weight: 400;
        margin-bottom: 20px;
    }

    .upload-box {
        border: 3px dashed #8e24aa;
        border-radius: 12px;
        background-color: #ffffff;
        padding: 35px;
        text-align: center;
        transition: 0.3s ease;
        box-shadow: 0 2px 12px rgba(0,0,0,0.05);
    }

    .upload-box:hover {
        border-color: #6a1b9a;
        background-color: #f3e5f5;
    }

    .stButton>button {
        background: linear-gradient(90deg, #8e24aa, #6a1b9a);
        color: white;
        border: none;
        border-radius: 10px;
        font-size: 17px;
        padding: 10px 30px;
        transition: all 0.3s ease-in-out;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.1);
    }

    .stButton>button:hover {
        transform: scale(1.05);
        background: linear-gradient(90deg, #ab47bc, #8e24aa);
    }

    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ------------------------- #
# 🧠 Model Loader
# ------------------------- #
@st.cache_resource
def load_tflite_model():
    model_path = "malaria_model.tflite"
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter

try:
    interpreter = load_tflite_model()
    st.toast("✅ Model loaded successfully!")
except Exception as e:
    st.error(f"❌ Failed to load model: {e}")
    st.stop()

# ------------------------- #
# 🩺 App Header
# ------------------------- #
st.markdown(f"""
<h1>
    <img src="https://cdn-icons-png.flaticon.com/512/3774/3774299.png" width="60">
    Malaria Detection
</h1>
""", unsafe_allow_html=True)
st.markdown("<h3>Upload a cell image and let AI detect malaria.</h3>", unsafe_allow_html=True)

# ------------------------- #
# 📤 Upload Section
# ------------------------- #
st.markdown("""
    <div class="upload-box">
        📤 <b>Upload a Blood Cell Image (.jpg / .png)</b>
    </div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"])

# ------------------------- #
# 🧬 Preprocessing Function
# ------------------------- #
def preprocess_image(image):
    img = image.resize((128, 128))
    img = np.array(img, dtype=np.float32) / 255.0
    if img.shape[-1] == 4:
        img = img[..., :3]
    img = np.expand_dims(img, axis=0)
    return img

# ------------------------- #
# 🔍 Prediction Logic
# ------------------------- #
if uploaded_file:
    col1, col2 = st.columns([1, 1])
    img = Image.open(uploaded_file).convert("RGB")

    with col1:
        st.image(img, caption="🧫 Uploaded Image", use_container_width=True)

    with col2:
        st.write("### 🔎 Analyzing sample...")
        img_array = preprocess_image(img)

        with st.spinner("Running AI model... please wait"):
            input_details = interpreter.get_input_details()
            output_details = interpreter.get_output_details()
            interpreter.set_tensor(input_details[0]['index'], img_array)
            interpreter.invoke()
            prediction = interpreter.get_tensor(output_details[0]['index'])
            confidence = float(prediction[0][0])

        st.write("### 📊 Prediction Results:")
        progress = int(confidence * 100 if confidence > 0.5 else (1 - confidence) * 100)
        st.progress(progress)
        time.sleep(0.5)

        if confidence > 0.5:
            st.error(f"🦠 **Malaria Detected!**\nConfidence: {confidence * 100:.2f}%")
            st.markdown("⚠️ Please consult a medical professional for proper treatment.")
        else:
            st.success(f"✅ **No Malaria Detected**\nConfidence: {(1 - confidence) * 100:.2f}%")
            st.markdown("💊 Blood cells appear normal and healthy.")

# ------------------------- #
# ⚙️ Footer
# ------------------------- #
st.markdown("---")
st.markdown("""
<center>
Powered by TensorFlow Lite & Streamlit
</center>
""", unsafe_allow_html=True)
