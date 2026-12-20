"""기숙사 세탁물 입고/출고 비교 - 웹 서버.
laundry_core.py, embedder_dino.py, ocr_room.py, assemble_models.py 는 수정하지 않고 import 해서 쓴다."""
import base64
import json
import logging
import os
import sys
import threading
import uuid
from collections import Counter, OrderedDict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from assemble_models import assemble  # noqa: E402
from laundry_core import (CLASS_KO, COUNT_ONLY, Bundle, Item, MatchConfig,  # noqa: E402
                          Store, compare_all, format_report)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("laundry")


# ------------------------------------------------------------------
# 1) 모델 복원 (조각 zip -> models/)
# ------------------------------------------------------------------
def _parts_dir() -> Path:
    for c in (os.environ.get("PARTS_DIR"), HERE / "parts", Path.home() / ".cache" / "laundry_parts"):
        if c and Path(c).is_dir():
            return Path(c)
    return HERE


assemble(_parts_dir(), HERE)
MODELS = HERE / "models"
DATA = Path(os.environ.get("DATA_DIR", HERE / "data"))
DATA.mkdir(parents=True, exist_ok=True)

TZ = ZoneInfo("Asia/Seoul")
VALID_ROOMS = [f"{f}{n:02d}" for f in (1, 2, 3) for n in range(1, 13)]
ROI = (0.05, 0.05, 0.95, 0.65)
CLASS_NAMES = json.loads((MODELS / "classes.json").read_text())
CALIB = json.loads((MODELS / "match_calibration.json").read_text())
COLOR_NAMES = ["검정", "흰색", "회색", "빨강", "주황", "노랑", "초록", "청록", "파랑", "남색",
               "보라", "분홍", "갈색", "베이지", "카키"]


def today() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%d")


# ------------------------------------------------------------------
# 2) 설정 (설정 화면에서 수정, data/settings.json 에 보관)
# ------------------------------------------------------------------
_mc = MatchConfig()
DEFAULTS = {
    "conf": 0.35, "iou": 0.7, "agnostic": True, "n_frames": 15,
    "w_emb": float(CALIB.get("w_emb", _mc.w_emb)),
    "w_color": float(CALIB.get("w_color", _mc.w_color)),
    "match_thr": float(CALIB.get("match_thr", _mc.match_thr)),
    "suggest_thr": _mc.suggest_thr, "weak_margin": _mc.weak_margin,
}
LIMITS = {"conf": (0.01, 0.99), "iou": (0.05, 0.99), "n_frames": (1, 60), "w_emb": (0, 1),
          "w_color": (0, 1), "match_thr": (0, 1), "suggest_thr": (0, 1), "weak_margin": (0, 0.5)}
SETTINGS_FILE = DATA / "settings.json"


def load_settings() -> dict:
    s = dict(DEFAULTS)
    if SETTINGS_FILE.exists():
        try:
            s.update({k: v for k, v in json.loads(SETTINGS_FILE.read_text()).items() if k in DEFAULTS})
        except Exception:
            log.warning("settings.json 을 읽지 못해 시작값을 씁니다")
    return s


def clean_settings(new: dict) -> dict:
    s = load_settings()
    for k, v in new.items():
        if k not in DEFAULTS:
            continue
        if k == "agnostic":
            s[k] = bool(v)
            continue
        v = float(v)
        lo, hi = LIMITS[k]
        v = min(max(v, lo), hi)
        s[k] = int(round(v)) if k == "n_frames" else v
    return s


def match_cfg(s: dict) -> MatchConfig:
    return MatchConfig(w_emb=s["w_emb"], w_color=s["w_color"], match_thr=s["match_thr"],
                       suggest_thr=s["suggest_thr"], weak_margin=s["weak_margin"])


# ------------------------------------------------------------------
# 3) 옷 탐지 (letterbox -> RGB -> /255, raw 출력이면 직접 디코드 + NMS)
# ------------------------------------------------------------------
def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list:
    order = scores.argsort()[::-1]
    area = (boxes[:, 2] - boxes[:, 0]).clip(0) * (boxes[:, 3] - boxes[:, 1]).clip(0)
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
        iou = inter / (area[i] + area[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


class Detector:
    def __init__(self, path: Path, n_classes: int):
        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.inp = inp.name
        h, w = inp.shape[2], inp.shape[3]
        self.h = h if isinstance(h, int) else 640
        self.w = w if isinstance(w, int) else 640
        self.nc = n_classes
        y = self.sess.run(None, {self.inp: np.zeros((1, 3, self.h, self.w), np.float32)})[0]
        self.out_shape = list(y.shape)
        self.kind = self._kind(y[0])
        log.info("clothes_det 입력 %s %sx%s, 출력 shape %s -> %s",
                 self.inp, self.w, self.h, self.out_shape, self.kind)

    def _kind(self, y):
        if y.ndim == 2 and y.shape[0] == 4 + self.nc and y.shape[1] != 4 + self.nc:
            return "raw_t"          # [4+nc, N]
        if y.ndim == 2 and y.shape[1] == 4 + self.nc:
            return "raw"            # [N, 4+nc]
        if y.ndim == 2 and y.shape[1] in (6, 7):
            return "nms"            # [N, x1 y1 x2 y2 score cls]
        raise RuntimeError(f"알 수 없는 탐지 출력 모양: {self.out_shape}")

    def __call__(self, img, conf: float, iou: float, agnostic: bool) -> list:
        H, W = img.shape[:2]
        r = min(self.h / H, self.w / W)
        nw, nh = int(round(W * r)), int(round(H * r))
        dx, dy = (self.w - nw) // 2, (self.h - nh) // 2
        canvas = np.full((self.h, self.w, 3), 114, np.uint8)
        canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = canvas[:, :, ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        y = self.sess.run(None, {self.inp: np.ascontiguousarray(x)})[0][0]

        if self.kind in ("raw", "raw_t"):
            if self.kind == "raw_t":
                y = y.T
            cls_scores = y[:, 4:4 + self.nc]
            cls = cls_scores.argmax(1)
            sc = cls_scores[np.arange(len(cls)), cls]
            m = sc >= conf
            b, sc, cls = y[m, :4], sc[m], cls[m]
            boxes = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                              b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1) if len(b) else np.zeros((0, 4))
            if agnostic:
                keep = nms(boxes, sc, iou) if len(sc) else []
            else:
                keep = []
                for c in np.unique(cls):
                    idx = np.where(cls == c)[0]
                    keep += [int(idx[k]) for k in nms(boxes[idx], sc[idx], iou)]
            boxes, sc, cls = boxes[keep], sc[keep], cls[keep]
        else:
            m = y[:, 4] >= conf
            boxes, sc, cls = y[m, :4], y[m, 4], y[m, 5].astype(int)

        out = []
        for bb, s, c in zip(boxes, sc, cls):
            x1 = float(np.clip((bb[0] - dx) / r, 0, W)); y1 = float(np.clip((bb[1] - dy) / r, 0, H))
            x2 = float(np.clip((bb[2] - dx) / r, 0, W)); y2 = float(np.clip((bb[3] - dy) / r, 0, H))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            out.append({"cls": CLASS_NAMES[int(c)], "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                        "score": round(float(s), 3)})
        out.sort(key=lambda d: -d["score"])
        return out


DETECTOR = Detector(MODELS / "clothes_det.onnx", len(CLASS_NAMES))

# DINOv2 임베딩: 못 돌리면 간이 비교 모드
from embedder_dino import color_feature, color_name  # noqa: E402

EMBEDDER, SIMPLE_REASON = None, ""
try:
    from embedder_dino import Embedder
    EMBEDDER = Embedder(str(MODELS / "dinov2_embed.onnx"))
    _e = EMBEDDER.embed([np.full((64, 64, 3), 127, np.uint8)])
    log.info("dinov2 임베딩 준비됨 (차원 %d)", _e.shape[1])
except Exception as ex:  # noqa: BLE001
    EMBEDDER, SIMPLE_REASON = None, f"{type(ex).__name__}: {ex}"
    log.warning("DINOv2 를 쓸 수 없어 간이 비교 모드로 전환: %s", SIMPLE_REASON)

READER, OCR_REASON = None, ""
try:
    from ocr_room import RoomReader
    READER = RoomReader(VALID_ROOMS, det_onnx=MODELS / "room_det.onnx", rec_onnx=MODELS / "room_rec.onnx",
                        roi=ROI, use_qr=False, accept_corrected=False)
    log.info("호실 OCR 준비됨")
except Exception as ex:  # noqa: BLE001
    OCR_REASON = f"{type(ex).__name__}: {ex}"
    log.warning("호실 OCR 을 쓸 수 없음: %s", OCR_REASON)

STORE = Store(str(DATA / "laundry.db"))
LOCK = threading.Lock()          # onnx 세션·sqlite 를 한 번에 한 요청만 쓰게
DRAFTS: "OrderedDict[str, dict]" = OrderedDict()


def decode(data: bytes):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "사진을 읽지 못했어요. 다른 사진으로 다시 시도해 주세요.")
    return img


def crop(img, box):
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    return img[max(y1, 0):max(y2, y1 + 2), max(x1, 0):max(x2, x1 + 2)]


# ------------------------------------------------------------------
# 4) 개수 안정화 (프레임별 종류별 개수의 최빈값)
# ------------------------------------------------------------------
def stabilize(dets: list) -> dict:
    per = [Counter(d["cls"] for d in dl) for dl in dets]
    totals = [sum(c.values()) for c in per]
    mode, ties = {}, []
    for c in CLASS_NAMES:
        vc = Counter(p.get(c, 0) for p in per).most_common()
        if len(vc) > 1 and vc[0][1] == vc[1][1]:
            ties.append(c)
        mode[c] = vc[0][0]
    spread = max(totals) - min(totals) if totals else 0
    # 대표 프레임: 종류별 개수가 최빈값과 같은 프레임 중 신뢰도 평균이 가장 높은 것
    def dist(i):
        return sum(abs(per[i].get(c, 0) - mode[c]) for c in CLASS_NAMES)

    def mean_score(i):
        return float(np.mean([d["score"] for d in dets[i]])) if dets[i] else 0.0

    rep = min(range(len(dets)), key=lambda i: (dist(i), -mean_score(i)))
    reasons = []
    if spread >= 2:
        reasons.append(f"프레임 사이 총개수 차이가 {spread}벌이에요")
    if ties:
        reasons.append("최빈값이 동점인 종류: " + ", ".join(CLASS_KO[c] for c in ties))
    if len(dets) < 3:
        reasons.append(f"프레임이 {len(dets)}장뿐이라 개수 안정성을 판단할 수 없어요")
    return {"mode": {c: n for c, n in mode.items() if n}, "totals": totals, "spread": spread,
            "ties": ties, "rep": rep, "rep_matches_mode": dist(rep) == 0,
            "unstable": spread >= 2 or bool(ties), "reasons": reasons}


ROTATIONS = [(0, None), (90, cv2.ROTATE_90_CLOCKWISE), (270, cv2.ROTATE_90_COUNTERCLOCKWISE), (180, cv2.ROTATE_180)]
ROOM_MAX_SIDE = 1600      # 큰 사진(12MP 등)은 줄여서 읽는다. 결과는 같고 훨씬 빠르다


def _read_once(img) -> dict:
    r = READER.read(img)
    return {k: (float(v) if isinstance(v, np.floating) else v) for k, v in r.items()}


def _sure(r) -> bool:
    return bool(r.get("room")) and not r.get("confirm")


def _better(a, b) -> bool:
    """a 가 b 보다 나은 결과인가: 확정 > 확인 필요 > 후보만 > 글자만, 같으면 확신도/글자 수."""
    rank = lambda r: (2 if _sure(r) else 1 if r.get("room") else 0.5 if r.get("suggest") else 0,
                      float(r.get("score") or 0), len(r.get("raw") or ""))
    return b is None or rank(a) > rank(b)


def read_room(img, rotate: bool = True) -> dict:
    """바구니의 호실 표시 사진 한 장에서 호실 읽기 (ROI 먼저, 못 읽으면 전체).
    OCR 은 글씨가 바로 서 있어야 읽히므로, 바로 읽히지 않으면 90°씩 돌려 4방향 중 가장 잘 읽힌 결과를 쓴다."""
    if READER is None:
        return {"room": None, "status": "unavailable", "raw": "", "score": 0.0, "confirm": False,
                "suggest": None, "source": "", "error": "호실 읽기를 쓸 수 없어요", "rotation": 0}
    k = ROOM_MAX_SIDE / max(img.shape[:2])
    if k < 1:
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    rots = ROTATIONS if rotate else ROTATIONS[:1]
    turned = lambda code: img if code is None else cv2.rotate(img, code)
    # 1) 빠른 판독(한 번씩)으로 글씨가 바로 선 방향을 찾는다. 그대로 일치하고 확신도가 높을 때만 확정
    quick = []
    for deg, code in rots:
        q = READER._read_ocr(turned(code))
        q["score"] = float(q.get("score") or 0)
        quick.append((deg, code, q))
        if q.get("room") and q.get("status") == "exact" and q["score"] >= READER.confirm_below:
            return {**q, "suggest": None, "confirm": False, "rotation": deg}
    # 2) 못 찾았으면 바로 선 방향과, 글자가 가장 많이 읽힌 방향만 꼼꼼하게(구역 → 전체, 보정 이미지) 다시 읽는다
    order = [rots[0]]
    deg2, code2, _ = max(quick, key=lambda x: len(x[2].get("raw") or ""))
    if deg2 != rots[0][0]:
        order.append((deg2, code2))
    best = None
    for deg, code in order:
        r = _read_once(turned(code))
        r["rotation"] = deg
        if _better(r, best):
            best = r
        if _sure(r):
            break
    return best


def shot_of(uid: str) -> int:
    """uid '305-IN-2-3' -> 묶음 2. 예전 형식 '305-IN-3' 은 묶음 1."""
    p = uid.split("-")
    return int(p[2]) if len(p) == 4 and p[2].isdigit() else 1


def room_summary(day: str, stage: str, room: str) -> dict:
    b = STORE.load_bundles(day, stage).get(room)
    items = b.items if b else []
    shots = {}
    for i in items:
        shots.setdefault(shot_of(i.uid), Counter())[i.cls] += 1
    return {"room": room, "stage": stage, "day": day, "total": len(items),
            "counts": dict(Counter(i.cls for i in items)),
            "shots": [{"shot": k, "counts": dict(v), "total": sum(v.values())} for k, v in sorted(shots.items())]}


def save_room(day: str, stage: str, room: str, items: list):
    """같은 (날짜, 단계, 호실)은 Store 가 덮어쓰므로, 누적한 전체 묶음을 다시 저장한다. 비면 기록을 지운다."""
    if items:
        STORE.save_bundle(day, stage, Bundle(room, items))
        return
    for (cid,) in STORE.con.execute("SELECT id FROM captures WHERE day=? AND stage=? AND room=?",
                                    (day, stage, room)).fetchall():
        STORE.con.execute("DELETE FROM items WHERE capture_id=?", (cid,))
        STORE.con.execute("DELETE FROM captures WHERE id=?", (cid,))
    STORE.con.commit()


# ------------------------------------------------------------------
# 5) API
# ------------------------------------------------------------------
app = FastAPI()


@app.middleware("http")
async def no_cache(request, call_next):
    # 화면 파일이 바뀌어도 브라우저가 예전 app.js 를 쓰지 않도록
    resp = await call_next(request)
    if not request.url.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp


@app.get("/api/status")
def status():
    return {"today": today(), "simple_mode": EMBEDDER is None, "simple_reason": SIMPLE_REASON,
            "ocr": READER is not None, "ocr_reason": OCR_REASON, "roi": ROI, "rooms": VALID_ROOMS,
            "classes": [{"key": c, "ko": CLASS_KO.get(c, c), "count_only": c in COUNT_ONLY} for c in CLASS_NAMES],
            "det": {"input": [DETECTOR.w, DETECTOR.h], "output_shape": DETECTOR.out_shape, "kind": DETECTOR.kind},
            "settings": load_settings(), "defaults": DEFAULTS}


@app.put("/api/settings")
def put_settings(body: dict):
    s = clean_settings(body)
    SETTINGS_FILE.write_text(json.dumps(s, ensure_ascii=False, indent=1))
    return s


@app.post("/api/settings/reset")
def reset_settings():
    if SETTINGS_FILE.exists():
        SETTINGS_FILE.unlink()
    return load_settings()


@app.post("/api/detect")
def detect(image: UploadFile = File(...)):
    s = load_settings()
    img = decode(image.file.read())
    with LOCK:
        boxes = DETECTOR(img, s["conf"], s["iou"], s["agnostic"])
    return {"w": img.shape[1], "h": img.shape[0], "boxes": boxes}


@app.post("/api/capture")
def capture(stage: str = Form(...), frames: list[UploadFile] = File(...)):
    if stage not in ("IN", "OUT"):
        raise HTTPException(400, "단계는 IN 또는 OUT 이어야 해요")
    s = load_settings()
    imgs = [decode(f.file.read()) for f in frames[-max(1, s["n_frames"]):]]
    with LOCK:
        dets = [DETECTOR(im, s["conf"], s["iou"], s["agnostic"]) for im in imgs]
        st = stabilize(dets)
        img = imgs[st["rep"]]
        items = [dict(d, color_name=color_name(crop(img, d["box"]))) for d in dets[st["rep"]]]
    did = uuid.uuid4().hex[:12]
    DRAFTS[did] = {"stage": stage, "img": img}
    while len(DRAFTS) > 20:
        DRAFTS.popitem(last=False)
    log.info("촬영 %s: 프레임 %d장, 총개수 %s, 최빈값 %s", stage, len(imgs), st["totals"], st["mode"])
    return {"draft_id": did, "stage": stage, "frame_index": st["rep"] + max(0, len(frames) - len(imgs)),
            "n_frames": len(imgs), "w": img.shape[1], "h": img.shape[0], "items": items,
            "stability": {k: v for k, v in st.items() if k != "rep"}}


@app.post("/api/room/read")
def room_read(images: list[UploadFile] = File(...)):
    """카메라는 흔들림에 대비해 여러 장을 보낸다. 차례로 읽어 처음 읽힌 결과를 쓴다."""
    imgs = [decode(f.file.read()) for f in images[:6]]
    best = None
    with LOCK:
        for n, img in enumerate(imgs):
            try:   # 못 읽을 때 원인을 볼 수 있도록 마지막 입력을 프로젝트 밖에 남긴다
                cv2.imwrite(f"/tmp/room_last_{n}.jpg", img)
            except Exception:
                pass
        # 카메라 여러 장: 각 장을 바로 선 방향으로 빠르게 읽어 보고, 안 되면 가장 또렷한 첫 장을 4방향으로 꼼꼼히 읽는다
        if len(imgs) > 1 and READER is not None:
            for n, img in enumerate(imgs[1:], 1):
                k = ROOM_MAX_SIDE / max(img.shape[:2])
                q = READER._read_ocr(cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img)
                if q.get("room") and q.get("status") == "exact" and float(q.get("score") or 0) >= READER.confirm_below:
                    best = {**q, "score": float(q["score"]), "suggest": None, "confirm": False, "rotation": 0, "frame": n}
                    break
        if best is None:
            best = read_room(imgs[0], rotate=True)
            best["frame"] = 0
        best["tried"] = len(imgs)
    log.info("호실 읽기: %d장 -> %s (raw=%r, frame=%s, 회전 %s°)", len(imgs), best.get("room"), best.get("raw"), best.get("frame"), best.get("rotation"))
    return best


@app.get("/api/room")
def room_get(room: str, stage: str):
    with LOCK:
        return room_summary(today(), stage, room)


class SaveItem(BaseModel):
    cls: str
    box: list[float]
    score: float = 1.0


class ShotBody(BaseModel):
    draft_id: str
    room: str
    items: list[SaveItem]
    replace: bool = False       # True: 오늘 이 호실의 기존 기록을 지우고 새로 시작
    replace_shot: int | None = None   # 이미 저장한 묶음을 고칠 때 그 묶음 번호


@app.post("/api/shot")
def add_shot(body: ShotBody):
    d = DRAFTS.get(body.draft_id)
    if d is None:
        raise HTTPException(404, "촬영 기록이 만료됐어요. 다시 찍어 주세요.")
    if body.room not in VALID_ROOMS:
        raise HTTPException(400, "호실을 목록에서 골라 주세요.")
    if d.get("used") and (body.replace_shot is None or d["used"] != (body.room, body.replace_shot)):
        raise HTTPException(409, "이 묶음은 이미 저장했어요.")
    img, stage, day = d["img"], d["stage"], today()
    with LOCK:
        prev = [] if body.replace else (STORE.load_bundles(day, stage).get(body.room) or Bundle(body.room)).items
        if body.replace_shot is not None:
            shot = body.replace_shot
            prev = [i for i in prev if shot_of(i.uid) != shot]
        else:
            shot = max((shot_of(i.uid) for i in prev), default=0) + 1
        crops = [crop(img, it.box) for it in body.items]
        embs = EMBEDDER.embed(crops) if (EMBEDDER is not None and crops) else None
        new = []
        for n, (it, c) in enumerate(zip(body.items, crops)):
            if it.cls not in CLASS_NAMES:
                raise HTTPException(400, f"알 수 없는 종류: {it.cls}")
            new.append(Item(it.cls, emb=None if embs is None else embs[n].astype(np.float32),
                            color=color_feature(c), box=tuple(it.box), score=it.score,
                            uid=f"{body.room}-{stage}-{shot}-{n + 1}", color_name=color_name(c)))
        save_room(day, stage, body.room, sorted(list(prev) + new, key=lambda i: shot_of(i.uid)))
        d["used"] = (body.room, shot)
        out = room_summary(day, stage, body.room)
    out["added"] = {"shot": shot, "counts": dict(Counter(i.cls for i in new)), "total": len(new)}
    return out


class UndoBody(BaseModel):
    room: str
    stage: str


@app.post("/api/shot/undo")
def undo_shot(body: UndoBody):
    day = today()
    with LOCK:
        b = STORE.load_bundles(day, body.stage).get(body.room)
        if not b or not b.items:
            raise HTTPException(404, "뺄 묶음이 없어요.")
        last = max(shot_of(i.uid) for i in b.items)
        save_room(day, body.stage, body.room, [i for i in b.items if shot_of(i.uid) != last])
        out = room_summary(day, body.stage, body.room)
    out["removed_shot"] = last
    return out


class RangeBody(BaseModel):
    start: str | None = None     # YYYY-MM-DD, 포함
    end: str | None = None       # YYYY-MM-DD, 포함
    all: bool = False            # True: 전체 기간


def _range_where(start, end, all_):
    if all_:
        return "1=1", ()
    if not start or not end:
        raise HTTPException(400, "시작 날짜와 끝 날짜를 골라 주세요.")
    if start > end:
        start, end = end, start
    return "day BETWEEN ? AND ?", (start, end)


@app.get("/api/records/count")
def records_count(start: str | None = None, end: str | None = None, all: bool = False):
    w, p = _range_where(start, end, all)
    with LOCK:
        caps = STORE.con.execute(f"SELECT id, day, stage FROM captures WHERE {w}", p).fetchall()
        items = sum(STORE.con.execute("SELECT COUNT(*) FROM items WHERE capture_id=?", (c[0],)).fetchone()[0] for c in caps)
    days = sorted({c[1] for c in caps})
    return {"captures": len(caps), "items": items, "days": days,
            "IN": sum(1 for c in caps if c[2] == "IN"), "OUT": sum(1 for c in caps if c[2] == "OUT")}


@app.post("/api/records/delete")
def records_delete(body: RangeBody):
    w, p = _range_where(body.start, body.end, body.all)
    with LOCK:
        ids = [r[0] for r in STORE.con.execute(f"SELECT id FROM captures WHERE {w}", p).fetchall()]
        STORE.con.executemany("DELETE FROM items WHERE capture_id=?", [(i,) for i in ids])
        STORE.con.executemany("DELETE FROM captures WHERE id=?", [(i,) for i in ids])
        STORE.con.commit()
    log.info("기록 삭제: %s %s -> %d건", w, p, len(ids))
    return {"deleted": len(ids)}


@app.get("/api/captures")
def captures(day: str | None = None):
    day = day or today()
    with LOCK:
        out = {st: {r: dict(b.counts()) for r, b in sorted(STORE.load_bundles(day, st).items()) if b.items}
               for st in ("IN", "OUT")}
    return {"day": day, **out}


def _onehot_color(name: str) -> np.ndarray:
    v = np.zeros(len(COLOR_NAMES) + 1, np.float32)
    v[COLOR_NAMES.index(name) if name in COLOR_NAMES else len(COLOR_NAMES)] = 1.0
    return v


def _simple(bundles: dict) -> dict:
    """간이 비교: 임베딩 없이 종류 + 색 이름(일치/불일치) + 개수로만 비교."""
    return {r: Bundle(r, [Item(i.cls, None, _onehot_color(i.color_name), i.box, i.score, i.uid, i.color_name)
                          for i in b.items]) for r, b in bundles.items()}


@app.get("/api/compare")
def compare(day: str | None = None, all: bool = False):
    day = day or today()
    s = load_settings()
    with LOCK:
        ins, outs = STORE.load_bundles(day, "IN"), STORE.load_bundles(day, "OUT")
    # 찍힌 호실로만 비교: 입고·출고가 모두 있는 호실만 비교하고, 한쪽만 있는 호실은 '대기'로 따로 알려 준다
    pending = {"IN_only": sorted(set(ins) - set(outs)), "OUT_only": sorted(set(outs) - set(ins))}
    both = set(ins) & set(outs)
    ins = {r: b for r, b in ins.items() if r in both}
    outs = {r: b for r, b in outs.items() if r in both}
    every = [i for b in list(ins.values()) + list(outs.values()) for i in b.items]
    simple = EMBEDDER is None or any(i.emb is None for i in every)
    if simple:
        ins, outs = _simple(ins), _simple(outs)
    res = compare_all(ins, outs, match_cfg(s))
    labels = {i.uid: i.label for i in every}
    return {"day": day, "simple_mode": simple, "result": res.to_dict(), "labels": labels,
            "report": format_report(res, only_problems=not all), "compared": len(both), "pending": pending}


# ------------------------------------------------------------------
# 6) 저장 없는 인식 API (/engine/*): BAZE 앱이 부른다. 기록은 BAZE 쪽에 두고, 여기서는 계산만 한다.
#    설정값은 요청마다 함께 받는다(이 서버가 꺼져도 잃을 것이 없게).
# ------------------------------------------------------------------
def _b64(v) -> str | None:
    return None if v is None else base64.b64encode(np.asarray(v, np.float32).tobytes()).decode()


def _unb64(s) -> np.ndarray | None:
    return None if not s else np.frombuffer(base64.b64decode(s), np.float32).copy()


def _req_settings(conf, iou, agnostic, n_frames=None) -> dict:
    raw = {k: v for k, v in (("conf", conf), ("iou", iou), ("n_frames", n_frames)) if v is not None}
    if agnostic is not None:
        raw["agnostic"] = str(agnostic).lower() in ("1", "true", "yes", "on")
    s = dict(DEFAULTS)
    for k, v in raw.items():
        if k == "agnostic":
            s[k] = v
            continue
        lo, hi = LIMITS[k]
        v = min(max(float(v), lo), hi)
        s[k] = int(round(v)) if k == "n_frames" else v
    return s


def _features(img, items: list) -> list:
    crops = [crop(img, it["box"]) for it in items]
    embs = EMBEDDER.embed(crops) if (EMBEDDER is not None and crops) else None
    out = []
    for n, (it, c) in enumerate(zip(items, crops)):
        if it["cls"] not in CLASS_NAMES:
            raise HTTPException(400, f"알 수 없는 종류: {it['cls']}")
        out.append({"cls": it["cls"], "box": [round(float(v), 1) for v in it["box"]],
                    "score": round(float(it.get("score", 1.0)), 3), "color_name": color_name(c),
                    "emb": None if embs is None else _b64(embs[n]), "color": _b64(color_feature(c))})
    return out


@app.get("/engine/status")
def engine_status():
    return {"simple_mode": EMBEDDER is None, "simple_reason": SIMPLE_REASON,
            "ocr": READER is not None, "ocr_reason": OCR_REASON, "roi": ROI, "rooms": VALID_ROOMS,
            "classes": [{"key": c, "ko": CLASS_KO.get(c, c), "count_only": c in COUNT_ONLY} for c in CLASS_NAMES],
            "det": {"input": [DETECTOR.w, DETECTOR.h], "output_shape": DETECTOR.out_shape, "kind": DETECTOR.kind},
            "defaults": DEFAULTS, "limits": LIMITS}


@app.post("/engine/detect")
def engine_detect(image: UploadFile = File(...), conf: float | None = Form(None),
                  iou: float | None = Form(None), agnostic: str | None = Form(None)):
    s = _req_settings(conf, iou, agnostic)
    img = decode(image.file.read())
    with LOCK:
        boxes = DETECTOR(img, s["conf"], s["iou"], s["agnostic"])
    return {"w": img.shape[1], "h": img.shape[0], "boxes": boxes}


@app.post("/engine/capture")
def engine_capture(frames: list[UploadFile] = File(...), conf: float | None = Form(None),
                   iou: float | None = Form(None), agnostic: str | None = Form(None),
                   n_frames: int | None = Form(None)):
    """정지 프레임 여러 장 -> 종류별 최빈값 + 대표 프레임의 박스와 비교용 특징(임베딩·색)."""
    s = _req_settings(conf, iou, agnostic, n_frames)
    imgs = [decode(f.file.read()) for f in frames[-max(1, s["n_frames"]):]]
    with LOCK:
        dets = [DETECTOR(im, s["conf"], s["iou"], s["agnostic"]) for im in imgs]
        st = stabilize(dets)
        img = imgs[st["rep"]]
        items = _features(img, dets[st["rep"]])
    log.info("engine 촬영: 프레임 %d장, 총개수 %s, 최빈값 %s", len(imgs), st["totals"], st["mode"])
    return {"frame_index": st["rep"] + max(0, len(frames) - len(imgs)), "n_frames": len(imgs),
            "w": img.shape[1], "h": img.shape[0], "items": items,
            "stability": {k: v for k, v in st.items() if k != "rep"}}


@app.post("/engine/features")
def engine_features(image: UploadFile = File(...), items: str = Form(...)):
    """사람이 고친 박스로 비교용 특징을 다시 구한다."""
    try:
        boxes = json.loads(items)
        assert isinstance(boxes, list)
    except Exception:
        raise HTTPException(400, "박스 목록을 읽지 못했어요.")
    img = decode(image.file.read())
    with LOCK:
        return {"items": _features(img, boxes)}


@app.post("/engine/room/read")
def engine_room_read(images: list[UploadFile] = File(...)):
    return room_read(images)


class CompareBody(BaseModel):
    ins: dict[str, list[dict]]
    outs: dict[str, list[dict]]
    settings: dict = {}
    all: bool = False


def _bundles(rooms: dict) -> dict:
    return {r: Bundle(r, [Item(i["cls"], emb=_unb64(i.get("emb")), color=_unb64(i.get("color")),
                               box=tuple(i["box"]) if i.get("box") else None, score=float(i.get("score", 1.0)),
                               uid=i["uid"], color_name=i.get("color_name") or "") for i in items])
            for r, items in rooms.items() if items}


@app.post("/engine/compare")
def engine_compare(body: CompareBody):
    """입고·출고가 모두 있는 호실의 옷 목록을 받아 비교만 한다."""
    s = dict(DEFAULTS)
    for k in ("w_emb", "w_color", "match_thr", "suggest_thr", "weak_margin"):
        if k in body.settings:
            lo, hi = LIMITS[k]
            s[k] = min(max(float(body.settings[k]), lo), hi)
    ins, outs = _bundles(body.ins), _bundles(body.outs)
    every = [i for b in list(ins.values()) + list(outs.values()) for i in b.items]
    simple = any(i.emb is None for i in every)
    if not simple:
        dims = {len(i.emb) for i in every}
        simple = len(dims) > 1
    if simple:
        ins, outs = _simple(ins), _simple(outs)
    with LOCK:
        res = compare_all(ins, outs, match_cfg(s))
    labels = {i.uid: i.label for i in every}
    return {"simple_mode": simple, "result": res.to_dict(), "labels": labels,
            "report": format_report(res, only_problems=not body.all)}


app.mount("/", StaticFiles(directory=HERE / "static", html=True), name="static")
