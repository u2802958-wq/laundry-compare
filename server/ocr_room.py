
"""
ocr_room.py - 호실 판별 (정해진 구역(ROI)을 잘라 PaddleOCR 계열 ONNX 모델(RapidOCR 런타임)로 읽음 -> 호실 목록 대조. QR 은 선택)
의존성: numpy, opencv-python, rapidocr, onnxruntime, laundry_core(resolve_room)

사용:
    reader = RoomReader(VALID_ROOMS, det_onnx="models/room_det.onnx", rec_onnx="models/room_rec.onnx",
                        roi=(0.05, 0.05, 0.95, 0.65))       # roi: 호실 글씨가 오도록 찍는 구역 (화면 비율). None 이면 전체
    r = reader.read(img_bgr)      # {room, status, source, raw, score, confirm}.  room 이 None 이면 '다시 찍어 주세요'
                                  # confirm=True 이면 '읽긴 했지만 보정했으니 사람이 확인' (status 가 exact 가 아닐 때)
"""
import cv2
import numpy as np
from laundry_core import resolve_room


def _enhance(img):
    """글씨가 흐리거나 대비가 낮을 때 한 번 더 시도하는 전처리: 2배 확대 + 대비 보정(CLAHE)."""
    big = cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(big, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


class RoomReader:
    def __init__(self, valid_rooms, det_onnx=None, rec_onnx=None, keys_txt=None, retry_enhanced=True, roi=None, use_qr=False, confirm_below=0.90, accept_corrected=False):
        from rapidocr import RapidOCR, EngineType
        self.valid = [str(r) for r in valid_rooms]
        self.qrs = [cv2.QRCodeDetector()]
        if hasattr(cv2, "QRCodeDetectorAruco"):      # OpenCV 4.8+ : 기울어지거나 작은 QR 에 더 강함
            self.qrs.insert(0, cv2.QRCodeDetectorAruco())
        self.retry = retry_enhanced
        self.roi = roi            # (x0, y0, x1, y1) 화면 비율. 이 구역을 먼저 읽고, 못 읽으면 전체 사진을 읽는다
        self.confirm_below = confirm_below   # OCR 확신도가 이 값보다 낮으면 '사람 확인' 표시
        self.accept_corrected = accept_corrected   # False(권장): 한 글자 보정한 값은 확정하지 않고 room=None + suggest(후보)로 돌려준다
        self.use_qr = use_qr      # 손글씨/인쇄 글씨 방식이면 False (QR 스티커를 쓸 때만 True)
        params = {"Det.engine_type": EngineType.ONNXRUNTIME, "Rec.engine_type": EngineType.ONNXRUNTIME}
        if det_onnx and rec_onnx:                  # 우리가 보관해 둔 ONNX 파일을 직접 사용 (인터넷 불필요)
            params.update({"Det.model_path": str(det_onnx), "Rec.model_path": str(rec_onnx)})
            if keys_txt:                           # 글자 사전이 모델 안에 없을 때만 필요
                params["Rec.rec_keys_path"] = str(keys_txt)
        self.engine = RapidOCR(params=params)

    # ---- QR ----
    def _read_qr(self, img):
        gray = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        for det in self.qrs:
            for im in (img, gray):
                try:
                    txt, _, _ = det.detectAndDecode(im)
                except cv2.error:
                    txt = ""
                if txt:
                    r = resolve_room(txt, self.valid, max_edit=0)
                    if r.room:
                        return {"room": r.room, "status": r.status, "source": "qr", "raw": txt, "score": 1.0}
        return None

    # ---- OCR ----
    def _read_ocr(self, img):
        res = self.engine(img, use_cls=False)
        txts = list(res.txts) if getattr(res, "txts", None) is not None else []
        scores = [float(s) for s in res.scores] if getattr(res, "scores", None) is not None else []
        if len(scores) != len(txts):
            scores = [0.5] * len(txts)
        order = list(range(len(txts)))
        boxes = getattr(res, "boxes", None)
        if boxes is not None and len(boxes) == len(txts) and len(txts) > 1:      # 조각난 숫자를 화면 왼쪽 -> 오른쪽 순서로 이어 붙인다
            order.sort(key=lambda i: float(np.mean(np.asarray(boxes[i], dtype=float)[:, 0])))
        txts_pos = [txts[i] for i in order]; scores_pos = [scores[i] for i in order]
        for t, s in sorted(zip(txts, scores), key=lambda x: -x[1]):      # 확신 높은 줄부터 호실 목록과 대조
            r = resolve_room(t, self.valid)
            if r.room:
                return {"room": r.room, "status": r.status, "source": "ocr", "raw": t, "score": s}
        if txts:                                                         # 전체를 이어 붙여 한 번 더
            joined = "".join(txts_pos)
            r = resolve_room(joined, self.valid)
            if r.room:
                return {"room": r.room, "status": r.status, "source": "ocr", "raw": joined,
                        "score": float(np.mean(scores_pos)) if scores_pos else 0.0}
        return {"room": None, "status": "invalid", "source": "ocr", "raw": "".join(txts), "score": 0.0}

    def _crop(self, img):
        if not self.roi:
            return img
        h, w = img.shape[:2]
        x0, y0, x1, y1 = self.roi
        return img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]

    def _read_text(self, img):
        r = self._read_ocr(img)
        if r["room"] is None and self.retry:
            r2 = self._read_ocr(_enhance(img))
            if r2["room"] is not None:
                r2["source"] = "ocr+enhance"
                return r2
        return r

    def read(self, img_bgr):
        """반환: {room, status, source, raw, score, confirm}.  room 이 None 이면 재촬영 요청.
        status: exact(그대로 일치) / corrected(한 글자 보정). 보정했거나 확신도가 낮으면 confirm=True ('사람 확인 필요')."""
        if self.use_qr:
            q = self._read_qr(img_bgr)
            if q:
                q["confirm"] = False
                return q
        r = self._read_text(self._crop(img_bgr))
        if r["room"] is None and self.roi:                 # 구역 밖에 쓰여 있을 수도 있으니 전체 사진으로 한 번 더
            r2 = self._read_text(img_bgr)
            if r2["room"] is not None:
                r2["source"] += "(전체)"
                r = r2
        r["suggest"] = None
        if r["room"] and r["status"] == "corrected" and not self.accept_corrected:
            r["suggest"], r["room"] = r["room"], None          # 보정한 값은 확정하지 않고 후보만 알려 준다
        r["confirm"] = bool(r["room"]) and (r["status"] != "exact" or r["score"] < self.confirm_below)
        return r

