"""Demo Streamlit: skrining dini disleksia dari tulisan tangan (MobileNetV2/EfficientNetB0 fine-tuned). Jalankan: streamlit run app.py"""
import os
import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps

CLASSES = ["Corrected", "Normal", "Reversal"]
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model_finetune.pt")


@st.cache_resource
def load_model():
    return torch.jit.load(MODEL_PATH).eval()


st.title("Skrining Dini Disleksia dari Tulisan Tangan")
st.caption("Upload gambar satu huruf. Model memprediksi Normal / Reversal / Corrected.")
st.warning("Alat bantu skrining per huruf, bukan alat diagnosis. Diagnosis disleksia tetap oleh tenaga profesional.")

if not os.path.exists(MODEL_PATH):
    st.error("model_finetune.pt belum ada. Jalankan dulu finetune.ipynb sampai selesai.")
    st.stop()

file = st.file_uploader("Gambar huruf", type=["png", "jpg", "jpeg"])

if file:
    img = Image.open(file).convert("L")
    if np.asarray(img).mean() > 127:  # dataset = huruf putih di latar hitam; latar terang dibalik
        img = ImageOps.invert(img)
    small = img.resize((28, 28))
    x = torch.from_numpy(np.asarray(small, dtype=np.float32) / 255).view(1, 1, 28, 28)
    with torch.no_grad():
        probs = torch.softmax(load_model()(x), 1)[0].numpy()

    c1, c2 = st.columns(2)
    c1.image(small.resize((140, 140), Image.NEAREST), caption="Input 28x28")
    c2.metric("Prediksi", CLASSES[int(probs.argmax())], f"{probs.max():.1%}")
    st.bar_chart({"probabilitas": dict(zip(CLASSES, probs.tolist()))})
