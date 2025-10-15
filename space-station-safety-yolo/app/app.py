#!/usr/bin/env python3
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import io

st.set_page_config(page_title="Space Station Safety Detector", layout="wide")

@st.cache_resource
def load_model(weights_path: str):
    return YOLO(weights_path)

st.title("Space Station Safety Equipment Detection")
st.write("Upload an image and run YOLO to detect 7 safety items.")

weights = st.text_input("Weights path", value="runs/yolo-safety/weights/best.pt")
col1, col2 = st.columns(2)

with col1:
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"]) 

with col2:
    conf = st.slider("Confidence", min_value=0.05, max_value=0.9, value=0.25, step=0.05)
    imgsz = st.select_slider("Image size", options=[320, 480, 640, 800, 960], value=640)

run = st.button("Run Detection")

if run:
    if uploaded is None:
        st.warning("Please upload an image first.")
    else:
        model = load_model(weights)
        image = Image.open(uploaded).convert("RGB")
        results = model.predict(source=np.array(image), conf=conf, imgsz=imgsz, verbose=False)
        if len(results) > 0:
            res = results[0]
            plotted = res.plot()  # numpy array (BGR)
            plotted_rgb = plotted[:, :, ::-1]
            st.image(plotted_rgb, caption="Detections", use_column_width=True)
            with st.expander("Raw predictions"):
                st.json(res.tojson())
        else:
            st.info("No detections.")
