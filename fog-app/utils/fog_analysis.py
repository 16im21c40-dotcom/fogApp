import cv2
import numpy as np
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

def generate_heatmap(ref_img, tgt_img):
    if ref_img.shape != tgt_img.shape:
        tgt_img = cv2.resize(tgt_img, (ref_img.shape[1], ref_img.shape[0]))

    ref_lab = cv2.cvtColor(ref_img, cv2.COLOR_BGR2Lab)
    tgt_lab = cv2.cvtColor(tgt_img, cv2.COLOR_BGR2Lab)

    L_diff = tgt_lab[:, :, 0] - ref_lab[:, :, 0]
    ab_diff = np.sqrt((tgt_lab[:, :, 1] - ref_lab[:, :, 1])**2 +
                      (tgt_lab[:, :, 2] - ref_lab[:, :, 2])**2)

    fog_map = (L_diff - ab_diff).astype(np.float32)  # 型を明示

    # 安全チェックを追加
    if fog_map.size == 0 or np.isnan(fog_map).any() or np.isinf(fog_map).any():
        fog_map_norm = np.zeros_like(fog_map, dtype=np.uint8)
    elif np.all(fog_map == fog_map.flat[0]):
        fog_map_norm = np.zeros_like(fog_map, dtype=np.uint8)
    else:
        fog_map_norm = cv2.normalize(fog_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    fig, ax = plt.subplots()
    ax.imshow(fog_map_norm, cmap='hot')
    ax.axis('off')

    from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
    canvas = FigureCanvas(fig)
    canvas.draw()

    img_array = np.frombuffer(canvas.buffer_rgba(), dtype=np.uint8)
    img_array = img_array.reshape(canvas.get_width_height()[::-1] + (4,))
    img_array = img_array[:, :, :3]  # RGBA → RGB
    plt.close(fig)
    return img_array