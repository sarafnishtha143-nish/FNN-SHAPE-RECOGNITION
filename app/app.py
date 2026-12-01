from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFilter

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SHAPE.AI — FNN Shape Recognition",
    page_icon=":material/shapes:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "shape_recognition_model.keras"
ACCURACY_PLOT_PATH = BASE_DIR / "models" / "training_accuracy.png"
LOSS_PLOT_PATH = BASE_DIR / "models" / "training_loss.png"
CONFUSION_MATRIX_PATH = BASE_DIR / "models" / "confusion_matrix.png"
DATASET_DIR = BASE_DIR / "dataset"

CLASS_NAMES = ["Heart", "Star", "Rhombus"]
CLASS_ICONS = {
    "Heart": ":material/favorite:",
    "Star": ":material/star:",
    "Rhombus": ":material/diamond:",
}
IMAGE_SIZE = 128


# ---------------------------------------------------------------------------
# Cached resources & data
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading FNN shape recognition model...")
def load_fnn_model() -> tf.keras.Model:
    """Load the trained Keras FNN model once per server process."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}")
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def generate_reference_shape(shape_name: str, size: int = IMAGE_SIZE) -> np.ndarray:
    """Generate a clean white-background, black-foreground reference shape."""
    img = Image.new("L", (size, size), color=255)
    draw = ImageDraw.Draw(img)
    center = size // 2

    if shape_name == "Heart":
        t = np.linspace(0, 2 * np.pi, 150)
        x = 16 * np.sin(t) ** 3
        y = (
            13 * np.cos(t)
            - 5 * np.cos(2 * t)
            - 2 * np.cos(3 * t)
            - np.cos(4 * t)
        )
        scale = 2.5 * (size / 128.0)
        pts = [
            (int(px), int(py))
            for px, py in zip(x * scale + size / 2, -y * scale + size / 2)
        ]
        draw.polygon(pts, fill=0)
    elif shape_name == "Star":
        pts_list: list[tuple[int, int]] = []
        outer_r = 48 * (size / 128.0)
        inner_r = 22 * (size / 128.0)
        for i in range(10):
            angle = -np.pi / 2 + i * np.pi / 5
            r = outer_r if i % 2 == 0 else inner_r
            pts_list.append(
                (int(center + r * np.cos(angle)), int(center + r * np.sin(angle)))
            )
        draw.polygon(pts_list, fill=0)
    else:  # Rhombus
        v_r = int(48 * (size / 128.0))
        h_r = int(35 * (size / 128.0))
        pts = [
            (center, center - v_r),
            (center + h_r, center),
            (center, center + v_r),
            (center - h_r, center),
        ]
        draw.polygon(pts, fill=0)

    return np.array(img, dtype=np.uint8)


@st.cache_data
def get_dataset_summary() -> tuple[pd.DataFrame, bool]:
    """Return class counts from local dataset if present, else training spec."""
    if DATASET_DIR.exists():
        rows = []
        total = 0
        for name in CLASS_NAMES:
            folder = DATASET_DIR / name.lower()
            count = len(list(folder.glob("*.png"))) if folder.exists() else 0
            total += count
            rows.append({"Shape": name, "Images": count})
        if total > 0:
            return pd.DataFrame(rows), True

    return (
        pd.DataFrame(
            [
                {"Shape": "Heart", "Images": 1000},
                {"Shape": "Star", "Images": 1000},
                {"Shape": "Rhombus", "Images": 1000},
            ]
        ),
        False,
    )


# ---------------------------------------------------------------------------
# Preprocessing & inference helpers
# ---------------------------------------------------------------------------
def _otsu_threshold(gray: np.ndarray) -> np.ndarray:
    """Apply Otsu binary thresholding using pure NumPy."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = gray.size
    sum_total = np.dot(np.arange(256), hist)
    sum_b = 0.0
    w_b = 0.0
    max_var = -1.0
    thresh = 127
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        var_between = w_b * w_f * (m_b - m_f) ** 2
        if var_between > max_var:
            max_var = var_between
            thresh = t
    return np.where(gray > thresh, np.uint8(255), np.uint8(0))


def preprocess_image(
    pil_image: Image.Image,
    *,
    apply_threshold: bool = False,
    invert_colors: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a PIL image into (model_input_1x16384, preview_128x128_uint8)."""
    gray_img = pil_image.convert("L")

    if apply_threshold:
        gray_img = gray_img.filter(ImageFilter.GaussianBlur(radius=1.2))
        gray_arr = _otsu_threshold(np.array(gray_img, dtype=np.uint8))
        gray_img = Image.fromarray(gray_arr, mode="L")

    resized_img = gray_img.resize(
        (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR
    )
    resized = np.array(resized_img, dtype=np.uint8)

    if invert_colors:
        resized = 255 - resized

    normalized = resized.astype("float32") / 255.0
    flattened = normalized.reshape(1, IMAGE_SIZE * IMAGE_SIZE)
    return flattened, resized


def predict_shape(
    model: tf.keras.Model, flattened: np.ndarray
) -> tuple[str, float, pd.DataFrame]:
    """Run FNN inference and return (predicted_label, confidence_pct, probs_df)."""
    probs = model.predict(flattened, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    pred_label = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx] * 100.0)

    probs_df = pd.DataFrame(
        {
            "Shape": CLASS_NAMES,
            "Confidence (%)": [round(float(p * 100.0), 2) for p in probs],
        }
    )
    return pred_label, confidence, probs_df


def record_prediction(source: str, label: str, confidence: float, signature: str) -> None:
    """Append a prediction to session history when the input changes."""
    if st.session_state.get("last_prediction_sig") == signature:
        return
    st.session_state["last_prediction_sig"] = signature
    st.session_state["prediction_history"].insert(
        0,
        {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Source": source,
            "Predicted shape": label,
            "Confidence (%)": round(confidence, 2),
        },
    )


def render_prediction_results(
    source_label: str,
    original_image: Image.Image,
    processed_preview: np.ndarray,
    pred_label: str,
    confidence: float,
    probs_df: pd.DataFrame,
    signature: str,
) -> None:
    """Render side-by-side input preview, prediction summary, and class probabilities."""
    record_prediction(source_label, pred_label, confidence, signature)

    col_left, col_right = st.columns([1.05, 1.2], gap="medium")

    with col_left:
        with st.container(border=True):
            st.subheader("Visual inspection")
            img_c1, img_c2 = st.columns(2, gap="small")
            with img_c1:
                st.caption("Input image")
                st.image(
                    original_image,
                    width="stretch",
                    alt=f"{source_label} input image",
                )
            with img_c2:
                st.caption("Model input (128×128 grayscale)")
                st.image(
                    processed_preview,
                    width="stretch",
                    alt="Preprocessed 128 by 128 grayscale image",
                )

    with col_right:
        with st.container(border=True):
            st.subheader("Prediction result")
            m1, m2 = st.columns(2, gap="small")
            with m1:
                st.metric(
                    "Detected shape",
                    pred_label,
                    border=True,
                )
            with m2:
                status_text = (
                    "High confidence"
                    if confidence >= 80
                    else "Moderate confidence"
                    if confidence >= 55
                    else "Low confidence"
                )
                st.metric(
                    "Confidence score",
                    f"{confidence:.2f}%",
                    status_text,
                    border=True,
                )

            st.caption("Class probability distribution")
            st.bar_chart(
                probs_df,
                x="Shape",
                y="Confidence (%)",
                height=210,
                alt="Class probability breakdown for Heart, Star, and Rhombus",
            )


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []
if "last_prediction_sig" not in st.session_state:
    st.session_state["last_prediction_sig"] = None
if "sample_choice" not in st.session_state:
    st.session_state["sample_choice"] = None

# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------
try:
    model = load_fnn_model()
    model_loaded = True
    model_error = ""
except Exception as exc:
    model = None
    model_loaded = False
    model_error = str(exc)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### :material/shapes: SHAPE.AI")
    st.caption("Feedforward Neural Network shape classifier")

    if model_loaded:
        st.badge("Model ready", icon=":material/check_circle:", color="green")
    else:
        st.badge("Model missing", icon=":material/error:", color="red")

    st.space("small")

    section = st.segmented_control(
        "Workspace section",
        options=["Dashboard", "Image upload", "Camera detector", "Model & metrics"],
        default="Dashboard",
        key="nav_section",
        width="stretch",
    )
    if section is None:
        section = "Dashboard"

    st.space("small")
    with st.container(border=True):
        st.caption("Model specifications")
        st.markdown(
            """
            - **Architecture:** 3-layer FNN
            - **Input:** `128 × 128` (`16,384`)
            - **Classes:** Heart, Star, Rhombus
            - **Session runs:** """
            + str(len(st.session_state["prediction_history"]))
        )

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("SHAPE.AI — Smart shape recognition")
st.caption(
    "Classify Heart, Star, and Rhombus shapes using a trained Feedforward Neural Network (FNN)."
)

if not model_loaded:
    st.error(
        f"Unable to load the trained model from `{MODEL_PATH}`: {model_error}",
        title="Model load error",
    )
    st.stop()

assert model is not None

# ---------------------------------------------------------------------------
# Section 1: Dashboard
# ---------------------------------------------------------------------------
if section == "Dashboard":
    dataset_df, is_local_dataset = get_dataset_summary()
    total_images = int(dataset_df["Images"].sum())
    total_params = int(model.count_params())

    with st.grid(4, gap="medium"):
        st.metric(
            "Shape classes",
            "3",
            "Heart · Star · Rhombus",
            border=True,
            height="stretch",
        )
        st.metric(
            "Training dataset",
            f"{total_images:,}",
            "1,000 per class" if total_images == 3000 else "Local dataset",
            border=True,
            height="stretch",
        )
        st.metric(
            "Model parameters",
            f"{total_params:,}",
            "16,384 → 128 → 64 → 3",
            border=True,
            height="stretch",
        )
        st.metric(
            "Session predictions",
            str(len(st.session_state["prediction_history"])),
            "Live inference log",
            border=True,
            height="stretch",
        )

    st.space("small")

    col_gallery, col_dist = st.columns([1.25, 1.0], gap="medium")

    with col_gallery:
        with st.container(border=True):
            st.subheader("Supported shape classes")
            st.caption(
                "Reference 128×128 grayscale patterns used to train the FNN."
                if not is_local_dataset
                else "Sample 128×128 patterns from the local training dataset."
            )
            g_cols = st.columns(3, gap="small")
            for idx, shape_name in enumerate(CLASS_NAMES):
                with g_cols[idx]:
                    sample_img = generate_reference_shape(shape_name)
                    st.image(
                        sample_img,
                        width="stretch",
                        alt=f"Reference {shape_name} shape",
                    )
                    st.markdown(f"**{CLASS_ICONS[shape_name]} {shape_name}**")

    with col_dist:
        with st.container(border=True):
            st.subheader("Dataset class balance")
            st.caption("Equal representation across all three target classes.")
            st.bar_chart(
                dataset_df,
                x="Shape",
                y="Images",
                height=240,
                alt="Dataset image count per shape class",
            )

    st.space("small")

    with st.container(border=True):
        st.subheader("Recent session predictions")
        history = st.session_state["prediction_history"]
        if history:
            history_df = pd.DataFrame(history)
            st.dataframe(
                history_df,
                hide_index=True,
                width="stretch",
                alt="Recent shape recognition predictions in this session",
            )
        else:
            st.caption(
                "No predictions yet in this session. Open **Image upload** or **Camera detector** to test the model."
            )

# ---------------------------------------------------------------------------
# Section 2: Image upload
# ---------------------------------------------------------------------------
elif section == "Image upload":
    with st.container(border=True):
        st.subheader("Upload a shape image")
        st.caption(
            "Upload a PNG, JPG, JPEG, or WEBP image, or click a sample button below to test instantly."
        )

        uploaded_file = st.file_uploader(
            "Choose an image file",
            type=["png", "jpg", "jpeg", "webp"],
            key="shape_uploader",
        )

        btn_cols = st.columns([1, 1, 1, 1.2], gap="small")
        with btn_cols[0]:
            if st.button("Sample: Heart", width="stretch", key="sample_heart"):
                st.session_state["sample_choice"] = "Heart"
        with btn_cols[1]:
            if st.button("Sample: Star", width="stretch", key="sample_star"):
                st.session_state["sample_choice"] = "Star"
        with btn_cols[2]:
            if st.button("Sample: Rhombus", width="stretch", key="sample_rhombus"):
                st.session_state["sample_choice"] = "Rhombus"
        with btn_cols[3]:
            if st.button("Clear sample", width="stretch", key="sample_clear"):
                st.session_state["sample_choice"] = None

        opt_c1, opt_c2 = st.columns(2, gap="small")
        with opt_c1:
            apply_thresh_upload = st.toggle(
                "Auto-threshold background",
                value=False,
                key="upload_thresh",
                help="Useful for photos of hand-drawn shapes on paper.",
            )
        with opt_c2:
            invert_upload = st.toggle(
                "Invert colors (light shape on dark background)",
                value=False,
                key="upload_invert",
            )

    active_image: Image.Image | None = None
    source_name = ""
    sig = ""

    if uploaded_file is not None:
        active_image = Image.open(uploaded_file)
        source_name = f"Upload ({uploaded_file.name})"
        sig = f"upload:{uploaded_file.name}:{uploaded_file.size}:{apply_thresh_upload}:{invert_upload}"
    elif st.session_state["sample_choice"] is not None:
        chosen = st.session_state["sample_choice"]
        arr = generate_reference_shape(chosen, size=256)
        active_image = Image.fromarray(arr)
        source_name = f"Sample ({chosen})"
        sig = f"sample:{chosen}:{apply_thresh_upload}:{invert_upload}"

    if active_image is not None:
        flattened, preview = preprocess_image(
            active_image,
            apply_threshold=apply_thresh_upload,
            invert_colors=invert_upload,
        )
        pred_label, confidence, probs_df = predict_shape(model, flattened)
        render_prediction_results(
            source_name,
            active_image,
            preview,
            pred_label,
            confidence,
            probs_df,
            sig,
        )
    else:
        st.caption("Waiting for an uploaded image or sample selection.")

# ---------------------------------------------------------------------------
# Section 3: Camera detector
# ---------------------------------------------------------------------------
elif section == "Camera detector":
    with st.container(border=True):
        st.subheader("Live camera shape detector")
        st.caption(
            "Take a photo of a dark-ink Heart, Star, or Rhombus on plain white paper for best accuracy."
        )

        cam_opt1, cam_opt2 = st.columns(2, gap="small")
        with cam_opt1:
            apply_thresh_cam = st.toggle(
                "Adaptive Otsu threshold (recommended for paper)",
                value=True,
                key="cam_thresh",
            )
        with cam_opt2:
            invert_cam = st.toggle(
                "Invert colors",
                value=False,
                key="cam_invert",
            )

        camera_frame = st.camera_input(
            "Capture shape from webcam",
            key="shape_camera_input",
        )

    if camera_frame is not None:
        cam_pil = Image.open(camera_frame)
        flattened, preview = preprocess_image(
            cam_pil,
            apply_threshold=apply_thresh_cam,
            invert_colors=invert_cam,
        )
        pred_label, confidence, probs_df = predict_shape(model, flattened)
        sig = f"camera:{camera_frame.size}:{apply_thresh_cam}:{invert_cam}"
        render_prediction_results(
            "Camera",
            cam_pil,
            preview,
            pred_label,
            confidence,
            probs_df,
            sig,
        )

# ---------------------------------------------------------------------------
# Section 4: Model & metrics
# ---------------------------------------------------------------------------
elif section == "Model & metrics":
    layer_rows: list[dict[str, Any]] = []
    for layer in model.layers:
        output_shape = getattr(layer, "output_shape", None)
        if output_shape is None and hasattr(layer, "output"):
            output_shape = tuple(layer.output.shape)
        activation = (
            layer.activation.__name__
            if hasattr(layer, "activation") and layer.activation is not None
            else "—"
        )
        layer_rows.append(
            {
                "Layer": layer.name,
                "Type": layer.__class__.__name__,
                "Output shape": str(output_shape),
                "Activation": activation,
                "Parameters": int(layer.count_params()),
            }
        )

    arch_col, meta_col = st.columns([1.4, 1.0], gap="medium")
    with arch_col:
        with st.container(border=True):
            st.subheader("FNN layer architecture")
            st.dataframe(
                pd.DataFrame(layer_rows),
                hide_index=True,
                width="stretch",
                alt="FNN model layer architecture and parameter counts",
            )

    with meta_col:
        with st.container(border=True):
            st.subheader("Training configuration")
            config_df = pd.DataFrame(
                [
                    {"Setting": "Optimizer", "Value": "Adam"},
                    {"Setting": "Loss function", "Value": "Sparse Categorical Crossentropy"},
                    {"Setting": "Epochs", "Value": "20"},
                    {"Setting": "Batch size", "Value": "32"},
                    {"Setting": "Train / test split", "Value": "80% / 20% stratified"},
                    {"Setting": "Total parameters", "Value": f"{model.count_params():,}"},
                ]
            )
            st.dataframe(
                config_df,
                hide_index=True,
                width="stretch",
                alt="Training hyperparameters and optimizer configuration",
            )

    st.space("small")

    eval_cols = st.columns(3, gap="medium")
    plots = [
        (eval_cols[0], "Training accuracy", ACCURACY_PLOT_PATH, "Training and validation accuracy curve"),
        (eval_cols[1], "Training loss", LOSS_PLOT_PATH, "Training and validation loss curve"),
        (eval_cols[2], "Confusion matrix", CONFUSION_MATRIX_PATH, "Model confusion matrix on test split"),
    ]
    for col, title, plot_path, alt_text in plots:
        with col:
            with st.container(border=True):
                st.markdown(f"**{title}**")
                if plot_path.exists():
                    st.image(str(plot_path), width="stretch", alt=alt_text)
                else:
                    st.caption(f"Plot not found at `{plot_path.name}`.")

    st.space("small")

    with st.container(border=True):
        st.subheader("Session prediction log")
        history = st.session_state["prediction_history"]
        if history:
            history_df = pd.DataFrame(history)
            st.dataframe(
                history_df,
                hide_index=True,
                width="stretch",
                alt="Full session prediction history log",
            )
            act1, act2 = st.columns([1, 1], gap="small")
            with act1:
                st.download_button(
                    "Download log as CSV",
                    data=history_df.to_csv(index=False).encode("utf-8"),
                    file_name="shape_ai_predictions.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with act2:
                if st.button("Clear session log", width="stretch", key="clear_log_btn"):
                    st.session_state["prediction_history"] = []
                    st.session_state["last_prediction_sig"] = None
                    st.rerun()
        else:
            st.caption("No predictions logged in this session yet.")

