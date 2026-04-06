import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import streamlit as st
import cv2
import numpy as np
from PIL import Image
from utils.detection import PPEDetector

st.set_page_config(page_title="PPE Detection Dashboard", layout="wide")

st.title("🦺 Smart Factory PPE Monitoring System")

detector = PPEDetector()

# Upload image
uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    frame = np.array(image)

    frame, violations = detector.process_frame(frame)

    st.image(frame, caption="Processed Image", width=700)
    if violations:
        st.error(f"⚠️ Violations: {violations}")
    else:
        st.success("✅ Safe - All PPE detected")

st.markdown("---")

# Webcam mode
if st.button("Start Webcam"):
    cap = cv2.VideoCapture(0)

    stframe = st.empty()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame, violations = detector.process_frame(frame)

        stframe.image(frame, channels="BGR")

    cap.release()
