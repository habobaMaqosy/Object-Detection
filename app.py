import io
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from ultralytics import YOLO

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Pink Sky | AI Bird Detection",
    page_icon="🕊️",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = os.getenv("PINKSKY_MODEL", "best.pt")

# ---------------- STYLE ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700&display=swap');

:root {
    --pink: #d96fa5;
    --deep: #9d477c;
    --lavender: #a58ad6;
    --ink: #49364b;
}
.stApp {
    background:
      radial-gradient(circle at 8% 4%, rgba(255,255,255,.95), transparent 27%),
      linear-gradient(135deg, #fff7fb 0%, #fce8f2 53%, #f0eaff 100%);
    color: var(--ink);
}
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
header {visibility: hidden;}
.block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1400px;}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #f8e5f0, #f0eafa);
    border-right: 1px solid #efd3e3;
}
.hero {
    padding: 2.2rem 2.4rem;
    border-radius: 26px;
    color: white;
    background:
      linear-gradient(115deg, rgba(176,83,137,.92), rgba(160,130,207,.82)),
      url('https://images.unsplash.com/photo-1470252649378-9c29740c9fa8?auto=format&fit=crop&w=1600&q=85');
    background-size: cover;
    background-position: center;
    box-shadow: 0 14px 35px rgba(160, 91, 145, .18);
    margin-bottom: 1.3rem;
}
.hero h1 {font-family:'Playfair Display',serif; font-size: clamp(2.1rem, 5vw, 3.5rem); margin:0;}
.hero p {font-size:1.02rem; margin:.5rem 0 0; max-width:650px; opacity:.96;}
.eyebrow {letter-spacing:.16em; text-transform:uppercase; font-size:.72rem; font-weight:800; opacity:.9;}
.section-title {font-family:'Playfair Display',serif; color:#9d477c; font-size:1.65rem; margin:1.3rem 0 .5rem;}
.panel {
    background:rgba(255,255,255,.78);
    border:1px solid #f0d5e4;
    border-radius:20px;
    padding:1.1rem 1.25rem;
    box-shadow:0 8px 25px rgba(154,91,132,.07);
}
.metric {
    background:rgba(255,255,255,.85);
    border:1px solid #efd2e2;
    border-radius:18px;
    padding:1rem 1.1rem;
}
.metric-label {color:#8f7187; font-size:.82rem; font-weight:600;}
.metric-value {color:#ad5688; font-size:1.8rem; font-weight:800;}
.stButton > button, .stDownloadButton > button {
    border:0; border-radius:12px; color:white;
    background:linear-gradient(100deg,#d96fa5,#a58ad6);
    font-weight:700; min-height:2.8rem;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    color:white; border:0; filter:brightness(1.04);
    box-shadow:0 6px 18px rgba(180,100,155,.22);
}
div[data-testid="stFileUploader"] {
    background:rgba(255,255,255,.65);
    border:1px dashed #d99abc; border-radius:16px; padding:.5rem;
}
.stTabs [data-baseweb="tab-list"] {gap:.5rem;}
.stTabs [data-baseweb="tab"] {
    background:rgba(255,255,255,.65); border-radius:10px 10px 0 0;
}
small, .stCaption {color:#8c7186;}
</style>
""", unsafe_allow_html=True)


# ---------------- MODEL ----------------
@st.cache_resource(show_spinner="Waking up the Pink Sky AI model...")
def load_model(model_path: str):
    return YOLO(model_path)

def get_device():
    return 0 if torch.cuda.is_available() else "cpu"

def model_ready():
    return Path(MODEL_PATH).is_file()

def detection_table(result, model):
    rows = []
    if result.boxes is None:
        return pd.DataFrame(columns=["Class", "Confidence", "Center X", "Center Y"])
    for box in result.boxes:
        class_id = int(box.cls[0].item())
        confidence = float(box.conf[0].item())
        x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
        rows.append({
            "Class": model.names[class_id],
            "Confidence": f"{confidence * 100:.1f}%",
            "Center X": round((x1 + x2) / 2, 1),
            "Center Y": round((y1 + y2) / 2, 1),
        })
    return pd.DataFrame(rows)

def render_hero(title, subtitle, eyebrow="AI-POWERED AERIAL VISION"):
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{eyebrow}</div>'
        f'<h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )

def metric_card(label, value):
    st.markdown(
        f'<div class="metric"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("## 🕊️ Pink Sky")
    st.caption("A little more magic in every frame.")
    st.markdown("---")
    page = st.radio(
        "EXPLORE",
        ["Home", "Image Studio", "Video Studio", "About"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**FLIGHT STATUS**")
    st.caption("GPU available" if torch.cuda.is_available() else "CPU inference mode")
    st.caption(f"Model file: {'Found ✓' if model_ready() else 'Not found'}")
    st.markdown("---")
    st.caption("YOLO · Computer Vision · Streamlit")


# ---------------- HOME ----------------
if page == "Home":
    render_hero(
        "See the sky differently.",
        "An elegant AI workspace for detecting birds in drone imagery and aerial video.",
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("DETECTION ENGINE", "YOLO26s")
    with c2:
        metric_card("INPUT MODES", "Images + Video")
    with c3:
        metric_card("PROCESSING", "On your device")

    st.markdown('<div class="section-title">Your sky, understood by AI</div>', unsafe_allow_html=True)
    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        st.markdown("""
        <div class="panel">
        <h3>✦ From aerial pixels to useful insight</h3>
        <p>Upload a drone image or video, choose a confidence threshold, and let your trained model locate birds with bounding boxes.</p>
        <ul>
          <li><b>Image Studio</b> — inspect one image and download its annotated result.</li>
          <li><b>Video Studio</b> — process a video frame by frame and preview the annotated clip.</li>
          <li><b>Detection details</b> — review detected classes and confidence scores.</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    with right:
        st.markdown("""
        <div class="panel">
        <h3>☁️ Designed for the open sky</h3>
        <p>A soft blush-and-lavender interface inspired by clouds, flight, and the freedom of birds.</p>
        <p><b>Tip:</b> High-resolution inference can help with tiny birds, but it may take longer on a CPU.</p>
        </div>
        """, unsafe_allow_html=True)

# ---------------- IMAGE STUDIO ----------------
elif page == "Image Studio":
    render_hero("Image Studio", "Drop in an aerial image and reveal what is flying through the frame.", "✧ SINGLE-IMAGE ANALYSIS")
    if not model_ready():
        st.error(f"Model file not found: `{MODEL_PATH}`. Put your trained `best.pt` beside `app.py`, or set PINKSKY_MODEL to its path.")
        st.stop()

    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"], key="image_upload")
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05, key="image_conf")
    imgsz = st.select_slider("Inference image size", options=[640, 800, 960, 1024], value=960, key="image_size")

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.markdown('<div class="section-title">Your uploaded frame</div>', unsafe_allow_html=True)
        st.image(image, use_container_width=True)
        if st.button("✨ Detect birds in this image", use_container_width=True):
            try:
                model = load_model(MODEL_PATH)
                with st.spinner("The AI is scanning the sky..."):
                    result = model.predict(
                        source=np.array(image), imgsz=imgsz, conf=conf,
                        device=get_device(), verbose=False
                    )[0]
                annotated = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)
                table = detection_table(result, model)
                count = len(table)
                avg_conf = (
                    np.mean([float(x.conf[0].item()) for x in result.boxes]) * 100
                    if result.boxes is not None and count else 0
                )
                st.markdown('<div class="section-title">Detection results</div>', unsafe_allow_html=True)
                a, b, c = st.columns(3)
                with a: metric_card("OBJECTS DETECTED", count)
                with b: metric_card("AVERAGE CONFIDENCE", f"{avg_conf:.1f}%")
                with c: metric_card("INFERENCE SIZE", f"{imgsz}px")
                st.image(annotated, caption="Pink Sky annotated image", use_container_width=True)
                if count:
                    st.dataframe(table, use_container_width=True, hide_index=True)
                else:
                    st.info("No objects were detected at this confidence threshold. Try lowering it.")
                out = io.BytesIO()
                Image.fromarray(annotated).save(out, format="PNG")
                st.download_button("↓ Download annotated image", out.getvalue(),
                                   "pink_sky_detection.png", "image/png",
                                   use_container_width=True)
            except Exception as exc:
                st.exception(exc)

# ---------------- VIDEO STUDIO ----------------
elif page == "Video Studio":
    render_hero("Video Studio", "Follow the movement. Process drone footage frame by frame.", "✧ AERIAL VIDEO ANALYSIS")
    if not model_ready():
        st.error(f"Model file not found: `{MODEL_PATH}`. Put your trained `best.pt` beside `app.py`, or set PINKSKY_MODEL to its path.")
        st.stop()

    uploaded_video = st.file_uploader(
        "Upload a video", type=["mp4", "mov", "avi", "mkv"], key="video_upload"
    )
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05, key="video_conf")
    imgsz = st.select_slider("Inference image size", options=[640, 800, 960], value=640, key="video_size")
    frame_step = st.select_slider(
        "Analyze every Nth frame",
        options=[1, 2, 3, 5],
        value=1,
        help="1 analyzes every frame. Larger values are faster but may miss brief appearances.",
    )

    if uploaded_video:
        st.video(uploaded_video)
        if st.button("✈️ Analyze video", use_container_width=True):
            model = load_model(MODEL_PATH)
            input_suffix = Path(uploaded_video.name).suffix or ".mp4"
            temp_input = tempfile.NamedTemporaryFile(delete=False, suffix=input_suffix)
            temp_output = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            temp_input.write(uploaded_video.getbuffer())
            temp_input.close()
            temp_output.close()

            cap = cv2.VideoCapture(temp_input.name)
            fps = cap.get(cv2.CAP_PROP_FPS)
            fps = fps if fps and fps > 0 else 25.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            writer = cv2.VideoWriter(
                temp_output.name,
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height),
            )

            if not cap.isOpened() or width <= 0 or height <= 0 or not writer.isOpened():
                cap.release()
                writer.release()
                st.error("This video could not be opened or encoded. Try an MP4 video (H.264) and upload it again.")
                st.stop()

            progress = st.progress(0, text="Preparing video...")
            status = st.empty()
            frame_index = 0
            analyzed_frames = 0
            total_detections = 0
            confidence_values = []

            try:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break

                    if frame_index % frame_step == 0:
                        result = model.predict(
                            source=frame, imgsz=imgsz, conf=conf,
                            device=get_device(), verbose=False
                        )[0]
                        annotated = result.plot()
                        analyzed_frames += 1
                        if result.boxes is not None and len(result.boxes):
                            total_detections += len(result.boxes)
                            confidence_values.extend(
                                result.boxes.conf.cpu().numpy().tolist()
                            )
                    else:
                        annotated = frame

                    writer.write(annotated)
                    frame_index += 1

                    if total_frames > 0 and (frame_index % 5 == 0 or frame_index == total_frames):
                        progress.progress(
                            min(frame_index / total_frames, 1.0),
                            text=f"Processing frame {frame_index:,} of {total_frames:,}..."
                        )
                    elif frame_index % 30 == 0:
                        status.caption(f"Processed {frame_index:,} frames...")

                cap.release()
                writer.release()
                progress.progress(1.0, text="Video analysis complete!")

                avg_conf = float(np.mean(confidence_values) * 100) if confidence_values else 0.0
                m1, m2, m3 = st.columns(3)
                with m1: metric_card("FRAMES PROCESSED", f"{frame_index:,}")
                with m2: metric_card("DETECTIONS", f"{total_detections:,}")
                with m3: metric_card("AVG. CONFIDENCE", f"{avg_conf:.1f}%")

                st.markdown('<div class="section-title">Your analyzed flight</div>', unsafe_allow_html=True)
                st.video(temp_output.name)
                with open(temp_output.name, "rb") as video_file:
                    st.download_button(
                        "↓ Download annotated video",
                        video_file.read(),
                        "pink_sky_annotated_video.mp4",
                        "video/mp4",
                        use_container_width=True,
                    )
                st.caption(
                    f"Analyzed {analyzed_frames:,} frames at a {frame_step}-frame interval. "
                    "Frames between analysis steps are retained without new detections."
                )
            except Exception as exc:
                cap.release()
                writer.release()
                st.exception(exc)
            finally:
                for path in (temp_input.name, temp_output.name):
                    try:
                        os.remove(path)
                    except OSError:
                        pass

# ---------------- ABOUT ----------------
elif page == "About":
    render_hero("A little about Pink Sky", "A computer-vision project that brings intelligent bird detection to aerial imagery.", "OUR STORY")
    st.markdown("""
    <div class="panel">
    <h3>🕊️ The idea</h3>
    <p>Pink Sky is an AI-powered bird detection interface for images and videos captured from drones. It uses a custom-trained Ultralytics YOLO model to locate objects and display confidence scores.</p>
    <h3>✦ Built with</h3>
    <p>Python · Streamlit · Ultralytics YOLO · OpenCV · PyTorch</p>
    </div>
    """, unsafe_allow_html=True)
