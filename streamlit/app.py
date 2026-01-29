import streamlit as st
from PIL import Image
import time

from utils.predictor import photo_pred, audio_pred


def main():
    st.set_page_config(
        page_title="Deepfake Detection System",
        layout="centered"
    )

    st.markdown(
        "<h1 style='text-align:center;'>Deepfake Detection System</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center;'>Image and Audio Deepfake Analysis</p>",
        unsafe_allow_html=True
    )

    st.markdown("<hr>", unsafe_allow_html=True)

    choice = st.radio(
        "Select input type",
        ["Image", "Audio"],
        horizontal=True
    )

    if choice == "Image":
        image_file = st.file_uploader(
            "Upload image (JPG / PNG)",
            ["jpg", "jpeg", "png"]
        )

        if image_file:
            st.image(Image.open(image_file), use_container_width=True)

            with st.spinner("Analyzing image..."):
                time.sleep(1)
                label, conf, color = photo_pred(image_file)

            st.markdown(
                f"""
                <div style="padding:1rem;border-radius:10px;background:{color};color:white;">
                    <h3>Prediction: {label}</h3>
                    <p>Fake confidence: {conf:.2f}%</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    else:
        audio_file = st.file_uploader(
            "Upload audio (WAV recommended)",
            ["wav", "mp3", "flac"]
        )

        if audio_file:
            st.audio(audio_file)

            with st.spinner("Analyzing audio..."):
                time.sleep(1)
                label, conf, color = audio_pred(audio_file)

            st.markdown(
                f"""
                <div style="padding:1rem;border-radius:10px;background:{color};color:white;">
                    <h3>Prediction: {label}</h3>
                    <p>Fake confidence: {conf:.2f}%</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.caption("Note: Audio model demonstrated on labeled benchmark samples.")


if __name__ == "__main__":
    main()
