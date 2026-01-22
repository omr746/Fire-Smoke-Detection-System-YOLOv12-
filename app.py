import streamlit as st
from ultralytics import YOLO
import os
import cv2
import tempfile

st.set_page_config(page_title="🔥 Fire & Smoke Detection", layout="wide")
st.title("Fire & Smoke Detection GUI (YOLO)")

# ----------------------------
# Paths
# ----------------------------
MODEL_PATH = "fire_smoke_model.pt"  # path to save/load model

st.success(f"Loaded existing model: {MODEL_PATH}")
model = YOLO(MODEL_PATH)

# ----------------------------
# Tabs: Image / Video / Webcam
# ----------------------------
tab1, tab2 = st.tabs(["Image", "Video"])

# ----------------------------
# IMAGE INFERENCE
# ----------------------------
with tab1:
    uploaded_img = st.file_uploader(
    "Upload an image", type=["jpg", "png", "jpeg"]
)

if uploaded_img:
    col1, col2 = st.columns(2)

    # LEFT: Original Image
    with col1:
        st.image(
            uploaded_img,
            caption="Uploaded Image",
            width=350
        )

    if st.button("Run Detection on Image"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(uploaded_img.read())
            tmp_path = tmp.name

        results = model.predict(source=tmp_path, save=False)
        img_result = results[0].plot()

        # RIGHT: Detection Result
        with col2:
            st.image(
                img_result,
                caption="Detection Result",
                  channels="BGR",
                width=350
            )


# ----------------------------
# VIDEO INFERENCE
# ----------------------------
with tab2:
    uploaded_video = st.file_uploader(
        "Upload a video", type=["mp4", "avi", "mov"]
    )

    if uploaded_video:
        suffix = os.path.splitext(uploaded_video.name)[1]
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tfile.write(uploaded_video.read())
        vid_path = tfile.name

        col1, col2 = st.columns(2)

        with col1:
            st.video(vid_path)
            st.markdown("**Original Video**")

        if st.button("Run Detection on Video"):
            cap = cv2.VideoCapture(vid_path)
            stframe = col2.empty()

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                # 🔥 SPEED BOOST
                frame = cv2.resize(frame, (640, 480))

                results = model.predict(
                    frame,
                    imgsz=640,
                    conf=0.4,
                    verbose=False
                )

                annotated = results[0].plot()
                stframe.image(
                    annotated,
                    channels="BGR",
                    width=350
                )

            cap.release()
            st.success("Video detection done!")


