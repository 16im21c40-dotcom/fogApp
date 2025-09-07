import streamlit as st
import numpy as np
from PIL import Image
import cv2
import os

from utils.fog_analysis import assess_fogginess, generate_heatmap
from utils.correction import correct_image

MAX_FILE_SIZE = 2 * 1024**3  # 2GB制限

def load_image(uploaded_file) -> np.ndarray:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    except Exception as e:
        st.error(f"画像の読み込みに失敗しました: {e}")
        return None

def is_valid_file(uploaded_file) -> bool:
    return uploaded_file.size <= MAX_FILE_SIZE

def get_unique_filename(base_dir, base_name, ext=".png"):
    full_path = os.path.join(base_dir, base_name + ext)
    counter = 1
    while os.path.exists(full_path):
        full_path = os.path.join(base_dir, f"{base_name}_{counter}{ext}")
        counter += 1
    return full_path

# ページ設定
st.set_page_config(page_title="Fog Analysis App", layout="wide")
st.title("画像の曇り解析ツール")

# 画像アップロードUI
col1, col2 = st.columns(2)
with col1:
    ref_file = st.file_uploader("基準画像をアップロード", type=["jpg", "png", "tif", "tiff"], key="ref")
with col2:
    tgt_file = st.file_uploader("比較画像をアップロード", type=["jpg", "png", "tif", "tiff"], key="tgt")

# 補正オプション（サイドバー）
st.sidebar.subheader("画像補正オプション")
correct_ref = st.sidebar.checkbox("基準画像に補正を適用する", value=False)
correct_tgt = st.sidebar.checkbox("比較画像に補正を適用する", value=False)

# 保存設定（サイドバー）
st.sidebar.subheader("保存設定")
user_filename = st.sidebar.text_input("保存ファイル名（拡張子不要）", value="fog_heatmap")

# 解析処理
if ref_file and tgt_file:
    if not is_valid_file(ref_file) or not is_valid_file(tgt_file):
        st.error("いずれかの画像が2GBを超えています。軽量な画像をご利用ください。")
    else:
        ref_img = load_image(ref_file)
        tgt_img = load_image(tgt_file)

        if ref_img is not None and tgt_img is not None:
            # 補正処理（選択された場合のみ）
            if correct_ref:
                ref_img = correct_image(ref_img)
            if correct_tgt:
                tgt_img = correct_image(tgt_img)

            # 曇り解析
            st.subheader("曇りスコア")
            result = assess_fogginess(ref_img, tgt_img)
            st.json(result)

            # 曇りヒートマップ生成と保存
            st.subheader("曇りヒートマップ")
            os.makedirs("assets", exist_ok=True)
            save_path = get_unique_filename("assets", user_filename)
            heatmap = generate_heatmap(ref_img, tgt_img, save_path=save_path)
            st.image(heatmap, caption="曇り領域の視覚化", use_column_width=True)
            st.success(f"ヒートマップを保存しました: {save_path}")

            # 補正前後の比較表示（任意）
            if correct_ref or correct_tgt:
                st.subheader("補正前後の比較")
                original_ref = load_image(ref_file) if correct_ref else None
                original_tgt = load_image(tgt_file) if correct_tgt else None
                images = []
                captions = []

                if original_ref is not None:
                    images.extend([original_ref, ref_img])
                    captions.extend(["基準画像（補正前）", "基準画像（補正後）"])
                if original_tgt is not None:
                    images.extend([original_tgt, tgt_img])
                    captions.extend(["比較画像（補正前）", "比較画像（補正後）"])

                st.image(images, caption=captions, use_column_width=True)