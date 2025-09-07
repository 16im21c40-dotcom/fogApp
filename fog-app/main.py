import streamlit as st
import numpy as np
import cv2
from PIL import Image
from utils.fog_analysis import assess_fogginess, generate_heatmap

MAX_FILE_SIZE = 2 * 1024**3  # 2GB

def load_image(uploaded_file) -> np.ndarray:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        return np.array(image)
    except Exception as e:
        st.error(f"画像の読み込みに失敗しました: {e}")
        return None

def is_valid_file(uploaded_file) -> bool:
    return uploaded_file.size <= MAX_FILE_SIZE

st.set_page_config(page_title="Fog Analysis App", layout="wide")
st.title("画像の曇り解析ツール")

col1, col2 = st.columns(2)
with col1:
    ref_file = st.file_uploader("基準画像をアップロード", type=["jpg", "png", "tif", "tiff"], key="ref")
with col2:
    tgt_file = st.file_uploader("比較画像をアップロード", type=["jpg", "png", "tif", "tiff"], key="tgt")

if ref_file and tgt_file:
    if not is_valid_file(ref_file) or not is_valid_file(tgt_file):
        st.error("いずれかの画像が2GBを超えています。軽量な画像をご利用ください。")
    else:
        ref_img = load_image(ref_file)
        tgt_img = load_image(tgt_file)

        if ref_img is not None and tgt_img is not None:
            st.subheader("曇りスコア")
            result = assess_fogginess(ref_img, tgt_img)
            st.json(result)

            st.subheader("曇りヒートマップ")
            heatmap = generate_heatmap(ref_img, tgt_img)
            st.image(heatmap, caption="曇り領域の視覚化", use_column_width=True)