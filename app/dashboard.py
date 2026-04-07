import streamlit as st
import numpy as np
from PIL import Image
import sys
import os

# ✅ FIX PATH
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# ✅ IMPORT ONLY (DON’T RECREATE CLASS)
from utils.detection import PPEDetector

st.title("🦺 Smart Factory PPE Detection")

detector = PPEDetector()

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    frame = np.array(image)

    # 🔥 CALL DETECTION
    frame, violations = detector.process_frame(frame)

    # 🔥 DISPLAY IMAGE
    st.image(frame, width=700)

    # 🔥 SHOW RESULT
    if violations:
        st.error(f"⚠️ Violations: {violations}")
    else:
        st.success("✅ Safe")