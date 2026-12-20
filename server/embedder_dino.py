
"""
embedder_dino.py - DINOv2 ONNX 임베딩 + 색 특징 (웹 앱용)
역할: 옷 크롭 이미지 -> 외관 벡터(L2 정규화) / 색 벡터(L2 정규화)
의존성: numpy, opencv-python, onnxruntime
"""
import numpy as np
import cv2
import onnxruntime as ort

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def _pad_square(img, fill=127):
    h, w = img.shape[:2]
    s = max(h, w)
    canvas = np.full((s, s, 3), fill, np.uint8)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    return canvas


class Embedder:
    def __init__(self, onnx_path, size=224, providers=None):
        self.size = size
        self.sess = ort.InferenceSession(onnx_path, providers=providers or ["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name

    def _prep(self, img_bgr):
        x = cv2.resize(_pad_square(img_bgr), (self.size, self.size), interpolation=cv2.INTER_AREA)
        x = x[:, :, ::-1].astype(np.float32) / 255.0
        return ((x - _MEAN) / _STD).transpose(2, 0, 1)

    def embed(self, crops, batch=16):
        """crops: BGR 이미지 리스트 -> (N, D) 배열"""
        if not crops:
            return np.zeros((0, 1), np.float32)
        outs = []
        for i in range(0, len(crops), batch):
            x = np.stack([self._prep(c) for c in crops[i:i + batch]]).astype(np.float32)
            e = self.sess.run(None, {self.inp: x})[0]
            outs.append(e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9))
        return np.concatenate(outs)


def color_feature(img_bgr, bins=8, center=0.6):
    """중앙부 LAB 3D 히스토그램 -> Hellinger(sqrt) -> L2 정규화. 배경 영향을 줄이려고 중앙만 사용."""
    img = cv2.resize(img_bgr, (64, 64), interpolation=cv2.INTER_AREA)
    m = int(64 * (1 - center) / 2)
    img = img[m:64 - m, m:64 - m]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    h = cv2.calcHist([lab], [0, 1, 2], None, [bins] * 3, [0, 256] * 3).flatten()
    h = np.sqrt(h / (h.sum() + 1e-9))
    return (h / (np.linalg.norm(h) + 1e-9)).astype(np.float32)


def color_name(img_bgr, center=0.6):
    """옷의 지배적인 색을 한국어 이름으로 (검정/흰색/회색/빨강/주황/노랑/초록/청록/파랑/남색/보라/분홍/갈색/베이지/카키).
    중앙부 픽셀을 LAB 에서 3개 군집으로 묶어 가장 큰 군집의 색을 이름으로 바꾼다.
    조명·세탁으로 색이 변하므로 '비슷한 색 이름'으로 보는 용도이며, 비교 판단은 color_feature 가 한다."""
    img = cv2.resize(img_bgr, (48, 48), interpolation=cv2.INTER_AREA)
    m = int(48 * (1 - center) / 2)
    img = img[m:48 - m, m:48 - m]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    k = 3 if len(lab) >= 30 else 1
    if k > 1:
        cv2.setRNGSeed(0)
        _, labels, centers = cv2.kmeans(lab, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0),
                                        1, cv2.KMEANS_PP_CENTERS)
        c = centers[np.bincount(labels.ravel()).argmax()]
    else:
        c = np.median(lab, axis=0)
    L, a, b = c[0] * 100.0 / 255.0, c[1] - 128.0, c[2] - 128.0
    return _lab_to_name(L, a, b)


def _lab_to_name(L, a, b):
    C = (a * a + b * b) ** 0.5
    h = np.degrees(np.arctan2(b, a)) % 360
    if C < 11:                                   # 거의 무채색
        if L < 28:
            return "검정"
        if L < 48:
            return "진회색"
        return "흰색" if L >= 86 else "회색"
    if L < 12 or (L < 22 and C < 22):
        return "검정"
    if C < 18 and L >= 88:
        return "흰색"
    if h >= 345 or h < 40:                       # 빨강 계열
        if L > 68 and C < 45:
            return "분홍"
        return "갈색" if (L < 38 and C < 40) else "빨강"
    if h < 78:                                   # 주황 계열
        if L < 52:
            return "갈색"
        if C < 32 and L > 70:
            return "베이지"
        return "주황"
    if h < 112:                                  # 노랑 계열
        if L < 62:
            return "카키" if C < 45 else "갈색"
        if C < 30 and L > 72:
            return "베이지"
        return "노랑"
    if h < 172:                                  # 초록 계열
        if L < 50 and C < 25:
            return "카키"
        return "연두" if (h < 135 and L > 68) else "초록"
    if h < 232:
        return "청록"
    if h < 312:                                  # 파랑 계열
        if L < 27:
            return "남색"
        return "하늘" if L > 66 else "파랑"
    if h < 336:
        return "보라"
    return "분홍" if L > 55 else "보라"

