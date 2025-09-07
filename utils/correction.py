import cv2
import numpy as np

def apply_clahe(image: np.ndarray, clip_limit=2.0, tile_grid_size=(8, 8)) -> np.ndarray:
    """LAB空間でCLAHEを適用し、局所コントラストを強調"""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2Lab)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_Lab2BGR)

def boost_saturation(image: np.ndarray, factor=1.3) -> np.ndarray:
    """HSV空間で彩度を増強し、色味を鮮やかに補正"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    s = np.clip(s.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    boosted = cv2.merge((h, s, v))
    return cv2.cvtColor(boosted, cv2.COLOR_HSV2BGR)

def correct_image(image: np.ndarray, clip_limit=2.0, saturation_factor=1.3) -> np.ndarray:
    """画像補正の統合処理：CLAHE＋彩度強調"""
    step1 = apply_clahe(image, clip_limit=clip_limit)
    step2 = boost_saturation(step1, factor=saturation_factor)
    return step2