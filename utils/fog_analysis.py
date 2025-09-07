import cv2
import numpy as np
import os
import matplotlib.pyplot as plt

def assess_fogginess(ref_img, tgt_img):
    ref_lab = cv2.cvtColor(ref_img, cv2.COLOR_BGR2Lab)
    tgt_lab = cv2.cvtColor(tgt_img, cv2.COLOR_BGR2Lab)

    L_diff = np.mean(tgt_lab[:, :, 0]) - np.mean(ref_lab[:, :, 0])
    ab_std_diff = np.std(ref_lab[:, :, 1:3]) - np.std(tgt_lab[:, :, 1:3])
    fog_score = L_diff + ab_std_diff

    return {
        "明度差": round(L_diff, 2),
        "彩度差": round(ab_std_diff, 2),
        "曇りスコア": round(fog_score, 2)
    }

def generate_heatmap(ref_img, tgt_img, save_path=None):
    if ref_img.shape != tgt_img.shape:
        tgt_img = cv2.resize(tgt_img, (ref_img.shape[1], ref_img.shape[0]))

    ref_lab = cv2.cvtColor(ref_img, cv2.COLOR_BGR2Lab)
    tgt_lab = cv2.cvtColor(tgt_img, cv2.COLOR_BGR2Lab)

    L_diff = tgt_lab[:, :, 0] - ref_lab[:, :, 0]
    ab_ref = ref_lab[:, :, 1:3]
    ab_tgt = tgt_lab[:, :, 1:3]
    ab_diff = np.linalg.norm(ab_ref - ab_tgt, axis=2)

    fog_score = np.maximum(L_diff, 0) * (255 - ab_diff)
    fog_score = fog_score.astype(np.float32)

    if fog_score.size == 0 or np.isnan(fog_score).any() or np.isinf(fog_score).any():
        fog_map_norm = np.zeros_like(fog_score, dtype=np.uint8)
    elif np.all(fog_score == fog_score.flat[0]):
        fog_map_norm = np.zeros_like(fog_score, dtype=np.uint8)
    else:
        fog_map_norm = cv2.normalize(fog_score, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    fig, ax = plt.subplots()
    ax.imshow(fog_map_norm, cmap='hot')
    ax.axis('off')

    # 保存処理（save_pathが指定されていれば保存）
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, bbox_inches='tight', pad_inches=0)

    # Streamlit表示用にRGB画像として返す
    from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
    canvas = FigureCanvas(fig)
    canvas.draw()
    img_array = np.frombuffer(canvas.buffer_rgba(), dtype=np.uint8)
    img_array = img_array.reshape(canvas.get_width_height()[::-1] + (4,))
    img_array = img_array[:, :, :3]
    plt.close(fig)
    return img_array
