from __future__ import annotations

import base64
import io
import os

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFilter, ImageFont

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
SECTIONS = ["Dashboard", "Image upload", "Camera detector", "Model & metrics"]
SECTION_ICONS = {
    "Dashboard": ":material/dashboard:",
    "Image upload": ":material/upload_file:",
    "Camera detector": ":material/photo_camera:",
    "Model & metrics": ":material/neurology:",
}
SHAPE_STYLE = {
    "Heart": {
        "icon": ":material/favorite:",
        "color_rgb": (236, 72, 153),  # Pink
        "bg_rgb": (253, 242, 248),
        "badge_color": "red",
        "hex": "#EC4899",
    },
    "Star": {
        "icon": ":material/star:",
        "color_rgb": (217, 119, 6),  # Warm Gold
        "bg_rgb": (255, 251, 235),
        "badge_color": "orange",
        "hex": "#D97706",
    },
    "Rhombus": {
        "icon": ":material/diamond:",
        "color_rgb": (141, 110, 99),  # Warm Light Brown
        "bg_rgb": (245, 239, 234),
        "badge_color": "violet",
        "hex": "#8D6E63",
    },
}
IMAGE_SIZE = 128


# ---------------------------------------------------------------------------
# Visual enhancements: Flying background tools, bold title bar, hover/click FX
# ---------------------------------------------------------------------------
def inject_visual_polish() -> None:
    """Render subtle flying background tools, bold styling, and hover/click effects."""
    st.html(
        """
        <style>
        /* Keep main app layered cleanly above floating background tools */
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(180deg, #FFFFFF 0%, #F7F5F2 55%, #F4F4F5 100%);
        }
        [data-testid="stMainBlockContainer"] {
            position: relative;
            z-index: 2;
        }

        /* Bold typography & crisp cards */
        h1, h2, h3 {
            font-weight: 800 !important;
            letter-spacing: -0.02em;
        }

        /* Title bar styling */
        .st-key-title_bar {
            background: linear-gradient(135deg, #FFFFFF 0%, #F5EFEA 60%, #F4F4F5 100%);
            border: 1.5px solid #D7C8BA !important;
            border-radius: 14px !important;
            padding: 0.75rem 1.25rem !important;
            box-shadow: 0 4px 18px rgba(141, 110, 99, 0.08);
        }

        /* Separate enhanced sidebar with warm light-brown/grey border & shadow */
        [data-testid="stSidebar"] {
            border-right: 2px solid #D7C8BA !important;
            box-shadow: 4px 0 20px rgba(141, 110, 99, 0.08);
        }

        /* Make sidebar collapse/expand arrow prominent */
        [data-testid="stSidebarCollapseButton"] button,
        [data-testid="collapsedControl"] button {
            background-color: #E8DDD3 !important;
            border: 1.5px solid #C4B09E !important;
            border-radius: 8px !important;
            transition: transform 0.2s ease, background-color 0.2s ease !important;
        }
        [data-testid="stSidebarCollapseButton"] button:hover,
        [data-testid="collapsedControl"] button:hover {
            background-color: #D7C8BA !important;
            transform: scale(1.08);
        }

        /* Hover & click effects on all buttons and interactive options */
        div.stButton > button,
        div.stDownloadButton > button,
        [data-baseweb="segmented-control"] button {
            font-weight: 700 !important;
            transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease, background-color 0.18s ease !important;
        }
        div.stButton > button:hover,
        div.stDownloadButton > button:hover,
        [data-baseweb="segmented-control"] button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 16px rgba(141, 110, 99, 0.18) !important;
            border-color: #8D6E63 !important;
        }
        div.stButton > button:active,
        div.stDownloadButton > button:active,
        [data-baseweb="segmented-control"] button:active {
            transform: scale(0.97) !important;
            box-shadow: 0 2px 6px rgba(141, 110, 99, 0.22) !important;
        }

        /* Hover lift on metric cards */
        [data-testid="stMetric"] {
            transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
        }
        [data-testid="stMetric"]:hover {
            transform: translateY(-3px);
            box-shadow: 0 8px 20px rgba(141, 110, 99, 0.12);
            border-color: #C4A484 !important;
        }

        /* Flying background tools & shapes layer */
        .floating-tools-bg {
            position: fixed;
            inset: 0;
            pointer-events: none;
            overflow: hidden;
            z-index: 0;
        }
        .float-item {
            position: absolute;
            font-size: 28px;
            font-weight: 800;
            opacity: 0.14;
            user-select: none;
            animation: floatDrift 16s ease-in-out infinite;
        }
        .float-1 { top: 10%; left: 12%; color: #EC4899; font-size: 34px; animation-duration: 14s; }
        .float-2 { top: 22%; left: 78%; color: #8D6E63; font-size: 30px; animation-duration: 18s; animation-delay: -3s; }
        .float-3 { top: 48%; left: 88%; color: #D97706; font-size: 36px; animation-duration: 15s; animation-delay: -6s; }
        .float-4 { top: 70%; left: 18%; color: #71717A; font-size: 32px; animation-duration: 20s; animation-delay: -2s; }
        .float-5 { top: 82%; left: 68%; color: #EC4899; font-size: 28px; animation-duration: 17s; animation-delay: -8s; }
        .float-6 { top: 36%; left: 46%; color: #A67B5B; font-size: 26px; animation-duration: 22s; animation-delay: -5s; }
        .float-7 { top: 60%; left: 54%; color: #52525B; font-size: 30px; animation-duration: 19s; animation-delay: -10s; }

        @keyframes floatDrift {
            0%   { transform: translate(0px, 0px) rotate(0deg); }
            25%  { transform: translate(18px, -24px) rotate(12deg); }
            50%  { transform: translate(-12px, -40px) rotate(-8deg); }
            75%  { transform: translate(-22px, -16px) rotate(10deg); }
            100% { transform: translate(0px, 0px) rotate(0deg); }
        }
        </style>

        <div class="floating-tools-bg" aria-hidden="true">
            <span class="float-item float-1">♥</span>
            <span class="float-item float-2">◆</span>
            <span class="float-item float-3">★</span>
            <span class="float-item float-4">⚙</span>
            <span class="float-item float-5">♥</span>
            <span class="float-item float-6">◈</span>
            <span class="float-item float-7">✦</span>
        </div>
        """
    )


_LIVE_CAM_COMPONENT = st.components.v2.component(
    "live_shape_camera",
    html="""
    <div class="cam-wrap">
      <div class="video-box">
        <video id="cam-video" autoplay playsinline muted></video>
        <div id="overlay-badge" class="overlay-badge">Waiting to start...</div>
      </div>
      <div class="cam-controls">
        <button id="btn-start" type="button" class="cam-btn primary">Start live camera</button>
        <button id="btn-stop" type="button" class="cam-btn">Stop</button>
        <span id="cam-status" class="cam-status">Ready</span>
      </div>
    </div>
    """,
    css="""
    .cam-wrap { display: flex; flex-direction: column; gap: 10px; font-family: inherit; }
    .video-box {
      position: relative;
      width: 100%;
      max-width: 640px;
      border-radius: 12px;
      overflow: hidden;
      border: 2px solid #D7C8BA;
      background: #18181B;
      min-height: 260px;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    #cam-video { width: 100%; height: auto; display: block; object-fit: cover; }
    .overlay-badge {
      position: absolute;
      top: 14px;
      left: 14px;
      background: rgba(24, 24, 27, 0.88);
      color: #FFFFFF;
      font-weight: 800;
      font-size: 18px;
      padding: 8px 14px;
      border-radius: 10px;
      border: 1.5px solid #D7C8BA;
      box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
      letter-spacing: 0.01em;
    }
    .cam-controls { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .cam-btn {
      padding: 8px 16px;
      border-radius: 8px;
      border: 1.5px solid #D7C8BA;
      background: #F4F4F5;
      color: #18181B;
      font-weight: 700;
      cursor: pointer;
    }
    .cam-btn.primary { background: #8D6E63; color: #FFFFFF; border-color: #8D6E63; }
    .cam-btn:hover { opacity: 0.92; }
    .cam-status { font-size: 13px; font-weight: 600; color: #52525B; }
    """,
    js="""
    export default function (component) {
      const { parentElement, data, setTriggerValue } = component;
      const video = parentElement.querySelector("#cam-video");
      const badge = parentElement.querySelector("#overlay-badge");
      const btnStart = parentElement.querySelector("#btn-start");
      const btnStop = parentElement.querySelector("#btn-stop");
      const status = parentElement.querySelector("#cam-status");
      if (!video || !badge || !btnStart || !btnStop || !status) return;

      if (data && data.overlayText) {
        badge.textContent = data.overlayText;
      }

      if (!parentElement._camState) {
        parentElement._camState = { stream: null, timer: null, canvas: document.createElement("canvas") };
      }
      const state = parentElement._camState;

      const stopCam = () => {
        if (state.timer) {
          clearInterval(state.timer);
          state.timer = null;
        }
        if (state.stream) {
          state.stream.getTracks().forEach(t => t.stop());
          state.stream = null;
        }
        video.srcObject = null;
        status.textContent = "Camera stopped";
      };

      const startCam = async () => {
        if (state.stream) return;
        status.textContent = "Starting camera...";
        try {
          let stream;
          try {
            stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" }, audio: false });
          } catch {
            stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
          }
          state.stream = stream;
          video.srcObject = stream;
          await video.play();
          status.textContent = "Live detection active";

          state.canvas.width = 160;
          state.canvas.height = 160;
          const ctx = state.canvas.getContext("2d");

          state.timer = setInterval(() => {
            if (!state.stream || video.readyState < 2) return;
            ctx.drawImage(video, 0, 0, 160, 160);
            const frameUrl = state.canvas.toDataURL("image/jpeg", 0.85);
            setTriggerValue("frame", frameUrl);
          }, 750);
        } catch (err) {
          status.textContent = "Camera permission denied or unavailable";
          badge.textContent = "Camera unavailable";
        }
      };

      btnStart.onclick = startCam;
      btnStop.onclick = stopCam;

      return () => {
        // Keep stream alive across reruns; only user Stop or page navigation closes it
      };
    }
    """,
)


def live_camera_widget(
    overlay_text: str,
    *,
    key: str = "live_cam_v2",
) -> Any:
    """Render the CCv2 live webcam detector and return its trigger payload."""
    return _LIVE_CAM_COMPONENT(
        key=key,
        data={"overlayText": overlay_text},
        on_frame_change=lambda: None,
    )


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
def generate_reference_shape(
    shape_name: str,
    size: int = IMAGE_SIZE,
    *,
    colored: bool = False,
) -> np.ndarray:
    """Generate a reference shape (colored for UI gallery, or black-on-white for FNN)."""
    style = SHAPE_STYLE.get(shape_name, SHAPE_STYLE["Rhombus"])
    if colored:
        img = Image.new("RGB", (size, size), color=style["bg_rgb"])
        fill_color: Any = style["color_rgb"]
    else:
        img = Image.new("L", (size, size), color=255)
        fill_color = 0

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
        draw.polygon(pts, fill=fill_color)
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
        draw.polygon(pts_list, fill=fill_color)
    else:  # Rhombus
        v_r = int(48 * (size / 128.0))
        h_r = int(35 * (size / 128.0))
        pts = [
            (center, center - v_r),
            (center + h_r, center),
            (center, center + v_r),
            (center - h_r, center),
        ]
        draw.polygon(pts, fill=fill_color)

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


def jump_to(target_section: str) -> None:
    """Navigate cleanly to a target workspace section."""
    st.session_state["active_section"] = target_section
    st.session_state["nav_section"] = target_section


def _draw_prediction_overlay(
    pil_img: Image.Image, pred_label: str, confidence: float
) -> Image.Image:
    """Draw the detected shape name and accuracy onto an RGB PIL image."""
    annotated = pil_img.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    overlay_text = f"{pred_label}: {confidence:.2f}%"
    try:
        font = ImageFont.load_default(size=max(22, annotated.width // 20))
    except TypeError:
        font = ImageFont.load_default()
    text_bbox = draw.textbbox((16, 16), overlay_text, font=font)
    pad = 10
    draw.rounded_rectangle(
        [
            text_bbox[0] - pad,
            text_bbox[1] - pad,
            text_bbox[2] + pad,
            text_bbox[3] + pad,
        ],
        radius=8,
        fill=(24, 24, 27),
    )
    draw.text((16, 16), overlay_text, fill=(255, 255, 255), font=font)
    return annotated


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
    shape_meta = SHAPE_STYLE.get(pred_label, SHAPE_STYLE["Rhombus"])

    col_left, col_right = st.columns([1.05, 1.2], gap="medium")

    with col_left:
        with st.container(border=True):
            st.subheader("Visual inspection")
            img_c1, img_c2 = st.columns(2, gap="small")
            with img_c1:
                st.caption("**Input image**")
                st.image(
                    original_image,
                    width="stretch",
                    alt=f"{source_label} input image",
                )
            with img_c2:
                st.caption("**Model input (128×128 grayscale)**")
                st.image(
                    processed_preview,
                    width="stretch",
                    alt="Preprocessed 128 by 128 grayscale image",
                )

    with col_right:
        with st.container(border=True):
            st.subheader("Prediction result")
            st.badge(
                f"{pred_label} detected",
                icon=shape_meta["icon"],
                color=shape_meta["badge_color"],
            )
            st.space("small")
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

            st.caption("**Class probability distribution**")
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
if "active_section" not in st.session_state:
    st.session_state["active_section"] = "Dashboard"
if "nav_section" not in st.session_state:
    st.session_state["nav_section"] = "Dashboard"

# Inject visual polish (flying tools, title bar, sidebar & hover effects)
inject_visual_polish()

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
# Sidebar (Separate enhanced panel with arrow jump controls)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## :material/shapes: **SHAPE.AI**")
    st.caption("**Feedforward Neural Network** · Smart Shape Studio")

    if model_loaded:
        st.badge("Model active", icon=":material/check_circle:", color="green")
    else:
        st.badge("Model missing", icon=":material/error:", color="red")

    st.space("small")
    st.markdown("**Jump to section** :material/arrow_downward:")

    for sec in SECTIONS:
        is_active = st.session_state["active_section"] == sec
        btn_type = "primary" if is_active else "secondary"
        if st.button(
            f"{SECTION_ICONS[sec]}  {sec}",
            key=f"side_jump_{sec}",
            icon=":material/arrow_forward:",
            icon_position="right",
            type=btn_type,
            width="stretch",
        ):
            jump_to(sec)
            st.rerun()

    st.space("small")
    with st.container(border=True):
        st.markdown("**Shape palette**")
        st.markdown(
            f":red-badge[:material/favorite: Pink Heart]  "
            f":orange-badge[:material/star: Gold Star]  "
            f":violet-badge[:material/diamond: Brown Rhombus]"
        )

    st.space("small")
    with st.container(border=True):
        st.markdown("**Model specs**")
        st.markdown(
            f"""
            - **Architecture:** 3-layer FNN
            - **Input:** `128 × 128` (`16,384`)
            - **Session runs:** **{len(st.session_state["prediction_history"])}**
            """
        )

# ---------------------------------------------------------------------------
# Top Title Bar + Quick-Jump Bar
# ---------------------------------------------------------------------------
with st.container(border=True, key="title_bar"):
    tb_left, tb_right = st.columns([2.2, 1.3], vertical_alignment="center")
    with tb_left:
        st.markdown(
            "## :material/shapes: **SHAPE.AI — Smart Shape Recognition**"
        )
        st.caption(
            "**Bold FNN Vision Studio** · Classify **Heart**, **Star**, and **Rhombus** via dashboard, image upload, or live camera."
        )
    with tb_right:
        st.markdown(
            ":red-badge[:material/favorite: Heart] "
            ":orange-badge[:material/star: Star] "
            ":violet-badge[:material/diamond: Rhombus]"
        )
        nav_choice = st.segmented_control(
            "Quick section jump",
            options=SECTIONS,
            key="nav_section",
            label_visibility="collapsed",
            width="stretch",
        )
        if nav_choice and nav_choice != st.session_state["active_section"]:
            st.session_state["active_section"] = nav_choice

section = st.session_state["active_section"]

st.space("small")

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
            st.subheader("Colored shape gallery")
            st.caption(
                "**Pink Heart**, **Gold Star**, and **Light-Brown Rhombus** — click a jump button below to test."
            )
            g_cols = st.columns(3, gap="small")
            for idx, shape_name in enumerate(CLASS_NAMES):
                meta = SHAPE_STYLE[shape_name]
                with g_cols[idx]:
                    colored_img = generate_reference_shape(shape_name, colored=True)
                    st.image(
                        colored_img,
                        width="stretch",
                        alt=f"Colored {shape_name} shape",
                    )
                    st.markdown(f"**{meta['icon']} {shape_name}**")
                    if st.button(
                        f"Test {shape_name}",
                        key=f"dash_test_{shape_name}",
                        icon=":material/arrow_forward:",
                        icon_position="right",
                        width="stretch",
                    ):
                        st.session_state["sample_choice"] = shape_name
                        jump_to("Image upload")
                        st.rerun()

    with col_dist:
        with st.container(border=True):
            st.subheader("Dataset class balance")
            st.caption(
                "Equal representation across all three target classes."
                if not is_local_dataset
                else "Verified counts from your local training dataset."
            )
            st.bar_chart(
                dataset_df,
                x="Shape",
                y="Images",
                height=250,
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
                "No predictions yet in this session. Jump to **Image upload** or **Camera detector** to test the model."
            )

# ---------------------------------------------------------------------------
# Section 2: Image upload
# ---------------------------------------------------------------------------
elif section == "Image upload":
    with st.container(border=True):
        st.subheader("Upload a shape image")
        st.caption(
            "Upload a PNG, JPG, JPEG, or WEBP image, or click a colored sample button below to test instantly."
        )

        uploaded_file = st.file_uploader(
            "Choose an image file",
            type=["png", "jpg", "jpeg", "webp"],
            key="shape_uploader",
        )

        btn_cols = st.columns([1, 1, 1, 1.1], gap="small")
        with btn_cols[0]:
            if st.button(
                "Sample: Heart",
                icon=":material/favorite:",
                width="stretch",
                key="sample_heart",
            ):
                st.session_state["sample_choice"] = "Heart"
        with btn_cols[1]:
            if st.button(
                "Sample: Star",
                icon=":material/star:",
                width="stretch",
                key="sample_star",
            ):
                st.session_state["sample_choice"] = "Star"
        with btn_cols[2]:
            if st.button(
                "Sample: Rhombus",
                icon=":material/diamond:",
                width="stretch",
                key="sample_rhombus",
            ):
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
    display_image: Image.Image | None = None
    source_name = ""
    sig = ""

    if uploaded_file is not None:
        active_image = Image.open(uploaded_file)
        display_image = active_image
        source_name = f"Upload ({uploaded_file.name})"
        sig = f"upload:{uploaded_file.name}:{uploaded_file.size}:{apply_thresh_upload}:{invert_upload}"
    elif st.session_state["sample_choice"] is not None:
        chosen = st.session_state["sample_choice"]
        arr_model = generate_reference_shape(chosen, size=256, colored=False)
        arr_colored = generate_reference_shape(chosen, size=256, colored=True)
        active_image = Image.fromarray(arr_model)
        display_image = Image.fromarray(arr_colored)
        source_name = f"Sample ({chosen})"
        sig = f"sample:{chosen}:{apply_thresh_upload}:{invert_upload}"

    if active_image is not None and display_image is not None:
        flattened, preview = preprocess_image(
            active_image,
            apply_threshold=apply_thresh_upload,
            invert_colors=invert_upload,
        )
        pred_label, confidence, probs_df = predict_shape(model, flattened)
        render_prediction_results(
            source_name,
            display_image,
            preview,
            pred_label,
            confidence,
            probs_df,
            sig,
        )
    else:
        st.caption("Waiting for an uploaded image or sample selection.")

# ---------------------------------------------------------------------------
# Section 3: Camera detector (Live Video + Instant Snapshot)
# ---------------------------------------------------------------------------
elif section == "Camera detector":
    with st.container(border=True):
        st.subheader("Live video shape detector")
        st.caption(
            "Runs directly in your browser over HTTPS (no STUN/TURN needed) and displays the detected shape name and accuracy live on the video screen."
        )

        cam_mode = st.segmented_control(
            "Camera mode",
            options=["Live video", "Instant snapshot"],
            default="Live video",
            key="cam_mode",
            width="stretch",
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

        if cam_mode == "Live video":

            @st.fragment
            def _live_cam_fragment() -> None:
                last_text = st.session_state.get(
                    "live_cam_overlay", "Click Start live camera"
                )
                cam_res = live_camera_widget(last_text, key="live_cam_v2")
                frame_data = getattr(cam_res, "frame", None)
                if isinstance(frame_data, str) and "," in frame_data:
                    raw_bytes = base64.b64decode(frame_data.split(",", 1)[1])
                    cam_pil = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                    flattened, _ = preprocess_image(
                        cam_pil,
                        apply_threshold=apply_thresh_cam,
                        invert_colors=invert_cam,
                    )
                    pred_label, confidence, probs_df = predict_shape(
                        model, flattened
                    )
                    overlay = f"{pred_label}: {confidence:.2f}%"
                    st.session_state["live_cam_overlay"] = overlay
                    st.success(
                        f"**Live Detection:** {pred_label}  |  **Accuracy / Confidence:** {confidence:.2f}%",
                        icon=SHAPE_STYLE.get(
                            pred_label, SHAPE_STYLE["Rhombus"]
                        )["icon"],
                    )
                    st.bar_chart(
                        probs_df,
                        x="Shape",
                        y="Confidence (%)",
                        height=180,
                        alt="Live camera class probability distribution",
                    )

            _live_cam_fragment()
        else:
            camera_frame = st.camera_input(
                "Capture shape from webcam",
                key="shape_camera_input",
            )
            if camera_frame is not None:
                cam_pil = Image.open(camera_frame).convert("RGB")
                flattened, preview = preprocess_image(
                    cam_pil,
                    apply_threshold=apply_thresh_cam,
                    invert_colors=invert_cam,
                )
                pred_label, confidence, probs_df = predict_shape(
                    model, flattened
                )
                cam_annotated = _draw_prediction_overlay(
                    cam_pil, pred_label, confidence
                )
                st.success(
                    f"**Detected shape:** {pred_label}  |  **Accuracy / Confidence:** {confidence:.2f}%",
                    icon=SHAPE_STYLE.get(
                        pred_label, SHAPE_STYLE["Rhombus"]
                    )["icon"],
                )
                sig = f"camera:{camera_frame.size}:{apply_thresh_cam}:{invert_cam}"
                render_prediction_results(
                    "Camera",
                    cam_annotated,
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
