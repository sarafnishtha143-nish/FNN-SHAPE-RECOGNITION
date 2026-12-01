
import streamlit as st
print("MARKER 1: Streamlit imported", flush=True)

import tensorflow as tf
print("MARKER 2: TensorFlow imported", flush=True)

import numpy as np
print("MARKER 3: NumPy imported", flush=True)

import cv2
print("MARKER 4: OpenCV imported", flush=True)

import av
print("MARKER 5: PyAV imported", flush=True)

from PIL import Image
from pathlib import Path

from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
    RTCConfiguration
)

print("MARKER 6: All imports completed", flush=True)

# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "shape_recognition_model.keras"
MODELS_DIR = PROJECT_ROOT / "models"

CLASS_NAMES = ["Heart", "Star", "Rhombus"]

SHAPE_ICONS = {
    "Heart": "♥",
    "Star": "★",
    "Rhombus": "◆"
}

SHAPE_COLORS = {
    "Heart": "#F4A0C0",
    "Star": "#F97316",
    "Rhombus": "#93C5FD"
}

# =====================================================
# 2. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="SHAPE.AI | Smart Recognition",
    page_icon="🔶",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 3. PREMIUM DARK THEME
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #101114;
    color: #F5F5F5;
    font-family: 'Inter', sans-serif;
}

[data-testid="stSidebar"] {
    background: #18191E;
    border-right: 1px solid #303137;
}

[data-testid="stSidebar"] h1 {
    color: #F97316;
    font-weight: 800;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #F97316;
    letter-spacing: -1px;
}

.subtitle {
    color: #A1A1AA;
    font-size: 15px;
    margin-top: -8px;
}

.section-title {
    font-size: 21px;
    font-weight: 700;
    color: #F5F5F5;
}

.shape-card {
    background: linear-gradient(145deg, #222329, #191A1F);
    border: 1px solid #34353C;
    border-radius: 18px;
    padding: 25px 15px;
    text-align: center;
    transition: all 0.3s ease;
}

.shape-card:hover {
    border-color: #F97316;
    transform: translateY(-4px);
}

.shape-symbol {
    font-size: 54px;
    margin-bottom: 8px;
}

.shape-name {
    font-size: 19px;
    font-weight: 700;
    color: #FFFFFF;
}

.shape-description {
    font-size: 12px;
    color: #A1A1AA;
}

.metric-card {
    background: #202127;
    border: 1px solid #34353C;
    border-radius: 15px;
    padding: 20px;
}

.result-card {
    background: linear-gradient(145deg, #272329, #1B1B20);
    border: 1px solid #F97316;
    border-radius: 20px;
    padding: 28px;
    text-align: center;
}

.result-symbol {
    font-size: 65px;
}

.result-name {
    font-size: 30px;
    font-weight: 800;
    color: #FFFFFF;
}

.result-confidence {
    font-size: 25px;
    font-weight: 700;
    color: #F97316;
}

div.stButton > button {
    background: linear-gradient(90deg, #F97316, #EA580C);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    min-height: 43px;
}

div.stButton > button:hover {
    background: #EA580C;
    color: white;
    border: 1px solid #FB923C;
}

[data-testid="stFileUploader"] {
    background: #1B1C22;
    border: 1px dashed #F97316;
    border-radius: 15px;
    padding: 15px;
}

[data-testid="stMetric"] {
    background: #202127;
    padding: 17px;
    border-radius: 14px;
    border: 1px solid #34353C;
}

.stTabs [data-baseweb="tab"] {
    color: #D4D4D8;
}

hr {
    border-color: #34353C;
}

.footer {
    text-align: center;
    color: #777780;
    font-size: 12px;
    padding: 15px;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# 4. LOAD TRAINED MODEL
# =====================================================

@st.cache_resource
def load_model():

    if MODEL_PATH.exists():
        return tf.keras.models.load_model(MODEL_PATH)

    return None


model = load_model()

# =====================================================
# 5. IMAGE PREPROCESSING AND PREDICTION
# =====================================================

def preprocess_image(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    resized = cv2.resize(
        gray,
        (128, 128)
    )

    normalized = resized.astype("float32") / 255.0

    flattened = normalized.reshape(1, 16384)

    return flattened


def predict_shape(image):

    if model is None:
        raise RuntimeError("Model not found.")

    processed = preprocess_image(image)

    probabilities = model.predict(
        processed,
        verbose=0
    )[0]

    predicted_index = int(np.argmax(probabilities))

    predicted_shape = CLASS_NAMES[predicted_index]

    confidence = float(probabilities[predicted_index] * 100)

    return predicted_shape, confidence, probabilities


# =====================================================
# 6. LIVE WEBCAM PROCESSOR
# =====================================================

class ShapeProcessor(VideoProcessorBase):

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        resized = cv2.resize(
            gray,
            (128, 128)
        )

        normalized = resized.astype("float32") / 255.0

        flattened = normalized.reshape(1, 16384)

        prediction = model.predict(
            flattened,
            verbose=0
        )[0]

        predicted_index = int(np.argmax(prediction))

        confidence = float(prediction[predicted_index] * 100)

        shape_name = CLASS_NAMES[predicted_index]

        text = f"{shape_name}: {confidence:.2f}%"

        cv2.rectangle(
            image,
            (10, 10),
            (420, 65),
            (25, 25, 25),
            -1
        )

        cv2.putText(
            image,
            text,
            (20, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 165, 255),
            2
        )

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )


# =====================================================
# 7. SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.markdown(
        "<h1>🔶 SHAPE.AI</h1>",
        unsafe_allow_html=True
    )

    st.caption("SMART SHAPE RECOGNITION")

    st.divider()

    st.markdown("### MAIN MENU")

    page = st.radio(
        "Navigate",
        [
            "Dashboard",
            "Image Recognition",
            "Live Webcam",
            "Model Performance",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### SYSTEM STATUS")

    if model is not None:
        st.success("FNN Model Loaded")
    else:
        st.error("Model Not Found")

    st.caption("TensorFlow + OpenCV + Streamlit")

    st.divider()

    st.caption("PROJECT VERSION 1.0")

# =====================================================
# 8. DASHBOARD
# =====================================================

if page == "Dashboard":

    st.markdown(
        "<div class='main-title'>Smart Shape Recognition</div>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<div class='subtitle'>"
        "An intelligent shape classification platform powered by FNN."
        "</div>",
        unsafe_allow_html=True
    )

    st.write("")

    # Shape cards

    col1, col2, col3 = st.columns(3)

    shapes = [
        ("♥", "Heart", "Heart Shape Recognition", "#F4A0C0"),
        ("★", "Star", "Five Point Star Recognition", "#F97316"),
        ("◆", "Rhombus", "Diamond Shape Recognition", "#93C5FD")
    ]

    for col, shape in zip(
        [col1, col2, col3],
        shapes
    ):

        symbol, name, description, color = shape

        with col:

            st.markdown(
                f"""
                <div class="shape-card">
                    <div class="shape-symbol"
                         style="color:{color};">
                        {symbol}
                    </div>
                    <div class="shape-name">{name}</div>
                    <div class="shape-description">
                        {description}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.write("")
    st.divider()

    st.markdown(
        "<div class='section-title'>PROJECT OVERVIEW</div>",
        unsafe_allow_html=True
    )

    st.write("")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Dataset Images",
        "3,000",
        "1,000 per class"
    )

    c2.metric(
        "Recorded Test Result",
        "98.33%",
        "590 / 600 correct"
    )

    c3.metric(
        "Shape Categories",
        "3",
        "Heart, Star, Rhombus"
    )

    st.write("")

    st.markdown(
        """
        <div class="metric-card">
            <h3 style="color:#F97316;">Welcome to SHAPE.AI</h3>
            <p style="color:#A1A1AA;">
            Upload an image or use your webcam to recognize
            geometric shapes using our trained Feedforward
            Neural Network model.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    left, right = st.columns(2)

    with left:

        st.markdown("### Technology Stack")

        st.write("🐍 Python")
        st.write("🧠 TensorFlow / Keras")
        st.write("👁️ OpenCV")
        st.write("📊 NumPy")
        st.write("🌐 Streamlit")

    with right:

        st.markdown("### Available Features")

        st.write("📤 Image Upload & Prediction")
        st.write("📷 Live Webcam Recognition")
        st.write("📈 Model Performance")
        st.write("🔬 FNN Architecture Details")

# =====================================================
# 9. IMAGE RECOGNITION
# =====================================================

elif page == "Image Recognition":

    st.markdown(
        "<div class='main-title'>Image Recognition</div>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<div class='subtitle'>"
        "Upload your image and let the FNN model identify its shape."
        "</div>",
        unsafe_allow_html=True
    )

    st.write("")

    if model is None:

        st.error("Trained model not found. Check your models folder.")

    else:

        uploaded_file = st.file_uploader(
            "Upload Heart, Star or Rhombus Image",
            type=["png", "jpg", "jpeg"],
            help="Upload a clear image containing one shape."
        )

        if uploaded_file is not None:

            try:

                image = Image.open(uploaded_file).convert("RGB")

                image_array = np.array(image)

                col1, col2 = st.columns([1, 1])

                with col1:

                    st.markdown("### Uploaded Image")

                    st.image(
                        image,
                        use_container_width=True
                    )

                with col2:

                    st.markdown("### Recognition")

                    st.write(
                        "Click below to run the trained FNN model."
                    )

                    if st.button(
                        "🔍 ANALYZE IMAGE",
                        use_container_width=True
                    ):

                        with st.spinner("Analyzing image..."):

                            predicted_shape, confidence, probabilities = predict_shape(
                                image_array
                            )

                        color = SHAPE_COLORS[predicted_shape]

                        symbol = SHAPE_ICONS[predicted_shape]

                        st.markdown(
                            f"""
                            <div class="result-card">
                                <div class="result-symbol"
                                     style="color:{color};">
                                    {symbol}
                                </div>
                                <div class="result-name">
                                    {predicted_shape}
                                </div>
                                <div class="result-confidence">
                                    {confidence:.2f}%
                                </div>
                                <p style="color:#A1A1AA;">
                                    Prediction Confidence
                                </p>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                        st.progress(
                            confidence / 100
                        )

                        st.success(
                            f"Recognized Shape: {predicted_shape}"
                        )

                        st.markdown("### Class Probabilities")

                        for name, probability in zip(
                            CLASS_NAMES,
                            probabilities
                        ):

                            st.write(
                                f"{SHAPE_ICONS[name]} {name}: "
                                f"{probability * 100:.2f}%"
                            )

                            st.progress(float(probability))

            except Exception as error:

                st.error(f"Unable to process image: {error}")

# =====================================================
# 10. LIVE WEBCAM
# =====================================================

elif page == "Live Webcam":

    st.markdown(
        "<div class='main-title'>Live Webcam Recognition</div>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<div class='subtitle'>"
        "Real-time shape classification using your camera."
        "</div>",
        unsafe_allow_html=True
    )

    st.write("")

    if model is None:

        st.error("Trained model not found.")

    else:

        st.info(
            "Allow camera permission in your browser to start recognition."
        )

        webrtc_streamer(
            key="shape-ai-camera",
            video_processor_factory=ShapeProcessor,
            media_stream_constraints={
                "video": True,
                "audio": False
            },
            rtc_configuration=RTCConfiguration({
                "iceServers": [
                    {
                        "urls": [
                            "stun:stun.l.google.com:19302"
                        ]
                    }
                ]
            }),
            async_processing=True
        )

        st.caption(
            "Press STOP to close your webcam session."
        )

# =====================================================
# 11. MODEL PERFORMANCE
# =====================================================

elif page == "Model Performance":

    st.markdown(
        "<div class='main-title'>Model Performance</div>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<div class='subtitle'>"
        "Training history and model evaluation visualizations."
        "</div>",
        unsafe_allow_html=True
    )

    st.write("")

    c1, c2, c3 = st.columns(3)

    c1.metric("Recorded Accuracy", "98.33%")
    c2.metric("Correct Predictions", "590")
    c3.metric("Evaluation Images", "600")

    st.divider()

    accuracy_path = MODELS_DIR / "training_accuracy.png"

    loss_path = MODELS_DIR / "training_loss.png"

    confusion_path = MODELS_DIR / "confusion_matrix.png"

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Training Accuracy")

        if accuracy_path.exists():

            st.image(
                str(accuracy_path),
                use_container_width=True
            )

        else:

            st.warning("Training accuracy graph not found.")

    with col2:

        st.markdown("### Training Loss")

        if loss_path.exists():

            st.image(
                str(loss_path),
                use_container_width=True
            )

        else:

            st.warning("Training loss graph not found.")

    st.divider()

    st.markdown("### Confusion Matrix")

    if confusion_path.exists():

        st.image(
            str(confusion_path),
            use_container_width=True
        )

    else:

        st.warning("Confusion matrix not found.")

    st.caption(
        "The displayed 98.33% is the result from the existing "
        "evaluation run. The same split was also used for validation."
    )

# =====================================================
# 12. ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.markdown(
        "<div class='main-title'>About SHAPE.AI</div>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<div class='subtitle'>"
        "Understanding the technology behind our recognition system."
        "</div>",
        unsafe_allow_html=True
    )

    st.write("")

    st.markdown("### Project Description")

    st.write("""
    SHAPE.AI is an intelligent shape recognition application
    that classifies three geometric shapes using a Feedforward
    Neural Network.

    The application integrates Python, TensorFlow, OpenCV
    and Streamlit for image-based and live camera recognition.
    """)

    st.divider()

    st.markdown("### Recognized Shape Classes")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown(
            "<h1 style='color:#F4A0C0;'>♥</h1> **Heart**",
            unsafe_allow_html=True
        )

    with c2:

        st.markdown(
            "<h1 style='color:#F97316;'>★</h1> **Star**",
            unsafe_allow_html=True
        )

    with c3:

        st.markdown(
            "<h1 style='color:#93C5FD;'>◆</h1> **Rhombus**",
            unsafe_allow_html=True
        )

    st.divider()

    st.markdown("### Technologies Used")

    technologies = [
        "Python",
        "TensorFlow",
        "Keras",
        "OpenCV",
        "NumPy",
        "Matplotlib",
        "Scikit-learn",
        "Streamlit"
    ]

    cols = st.columns(4)

    for index, technology in enumerate(technologies):

        with cols[index % 4]:

            st.markdown(
                f"""
                <div class="metric-card"
                     style="text-align:center;margin-bottom:10px;">
                    <b>{technology}</b>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.divider()

    st.markdown("### FNN Model Architecture")

    st.code("""
INPUT LAYER
16384 Features

       ↓

HIDDEN LAYER 1
128 Neurons | ReLU

       ↓

HIDDEN LAYER 2
64 Neurons | ReLU

       ↓

OUTPUT LAYER
3 Neurons | Softmax

Optimizer: Adam
Loss: Sparse Categorical Crossentropy
""")

    st.markdown("### Dataset Information")

    st.write("""
    Heart: 1,000 Images

    Star: 1,000 Images

    Rhombus: 1,000 Images

    Total: 3,000 Images
    """)

    st.metric("Recorded Evaluation Result", "98.33%")

# =====================================================
# 13. FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        <b style="color:#F97316;">SHAPE.AI</b>
        <br>
        Smart Shape Recognition Platform
        <br>
        Built with Python · TensorFlow · OpenCV · Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
