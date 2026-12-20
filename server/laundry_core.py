
"""
laundry_core.py  -  빨래 IN/OUT 비교 로직 (ML 의존성 없음: numpy, scipy만 사용)

웹 앱에서  `from laundry_core import ...`  로 가져다 쓴다.

[역할]
 1) resolve_room()   : OCR이 읽은 글자를 실제 호실 목록과 대조해 보정/검증
 2) compare_all()    : 호실별 IN 묶음 vs OUT 묶음 비교
                       - 빠진 옷 / 남의 옷 / 개수 차이
                       - 남의 옷이 어느 방 것인지 추정 (헝가리안 매칭)
 3) Store            : SQLite 저장/불러오기 (입고·출고 기록)
 4) format_report()  : 결과를 "빠짐: 초록 하의 1" 같은 문장으로

[전제]
 - Item 하나 = 검출된 옷 한 벌 (YOLO 클래스 + DINOv2 임베딩 + 색 특징)
 - 양말/속옷은 개별 식별을 포기하고 '개수'만 비교 (COUNT_ONLY)
"""
from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

# ------------------------------------------------------------------
# 설정
# ------------------------------------------------------------------
# YOLO data.yaml 의 names 순서와 반드시 같아야 한다.
CLASSES = ["top", "bottom", "outer", "sock", "underwear", "towel", "other"]
CLASS_KO = {"top": "상의", "bottom": "하의", "outer": "아우터", "sock": "양말",
            "underwear": "속옷", "towel": "수건", "other": "기타"}
COUNT_ONLY = {"sock", "underwear"}   # 개수만 비교하는 클래스


@dataclass
class MatchConfig:
    w_emb: float = 0.7         # DINOv2 임베딩 유사도 가중치
    w_color: float = 0.3       # 색 히스토그램 유사도 가중치
    match_thr: float = 0.60    # 같은 방 안에서 '같은 옷'으로 인정하는 최소 유사도
    suggest_thr: float = 0.50  # 남의 옷의 주인 방을 제안하는 최소 유사도
    weak_margin: float = 0.08  # match_thr + margin 미만이면 '약한 매칭'(사람 확인 권장)
    # ※ 값은 반드시 DINOv2 노트북의 평가 결과로 보정할 것 (초기값은 가정)


# ------------------------------------------------------------------
# 데이터 구조
# ------------------------------------------------------------------
@dataclass
class Item:
    cls: str
    emb: Optional[np.ndarray] = None     # DINOv2 임베딩 (L2 정규화)
    color: Optional[np.ndarray] = None   # 색 특징 (L2 정규화)
    box: Optional[tuple] = None          # (x1, y1, x2, y2) 원본 사진 좌표
    score: float = 1.0                   # 검출 신뢰도
    uid: str = ""                        # 화면 표시용 식별자 (예: "305-IN-3")
    color_name: str = ""                 # 사람이 읽는 색 이름 (예: "초록"). embedder_dino.color_name 으로 구함

    @property
    def label(self) -> str:
        """사람이 읽는 이름: '초록 하의'. 색 이름이 없으면 '하의'."""
        return f"{self.color_name} {CLASS_KO.get(self.cls, self.cls)}".strip()

    def brief(self) -> dict:
        return {"uid": self.uid, "cls": self.cls, "cls_ko": CLASS_KO.get(self.cls, self.cls),
                "color_name": self.color_name, "label": self.label,
                "box": list(map(float, self.box)) if self.box is not None else None,
                "score": round(float(self.score), 3)}


@dataclass
class Bundle:
    room: str
    items: list = field(default_factory=list)

    def counts(self) -> Counter:
        return Counter(i.cls for i in self.items)


# ------------------------------------------------------------------
# 1) 호실 문자열 보정
# ------------------------------------------------------------------
_CONFUSE = str.maketrans({"O": "0", "o": "0", "D": "0", "I": "1", "l": "1", "|": "1",
                          "Z": "2", "S": "5", "s": "5", "B": "8", "g": "9"})


def _edit_distance(a: str, b: str) -> int:
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, dp[0] = dp[0], i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (ca != cb))
            prev = cur
    return dp[-1]


@dataclass
class RoomResult:
    room: Optional[str]
    status: str        # exact | corrected | ambiguous | invalid
    raw: str = ""
    candidates: list = field(default_factory=list)


def resolve_room(text: str, valid_rooms, max_edit: int = 1) -> RoomResult:
    """OCR 결과를 호실 목록과 대조. 목록에 없으면 오인식으로 보고 None."""
    valid = {str(r) for r in valid_rooms}
    # 글자 3개 이상 이어진 단어(LAUNDRY 같은 인쇄 문구)는 호실이 아니므로 먼저 지운다
    s = re.sub(r"[A-Za-z]{3,}", " ", text or "").translate(_CONFUSE)
    digits = re.sub(r"\D", "", s)
    if digits in valid:
        return RoomResult(digits, "exact", text)
    if not digits:
        return RoomResult(None, "invalid", text)
    scored = sorted((_edit_distance(digits, r), r) for r in valid)
    near = [r for d, r in scored if d <= max_edit]
    if len(near) == 1:
        return RoomResult(near[0], "corrected", text, near)
    if len(near) > 1:
        return RoomResult(None, "ambiguous", text, near)
    return RoomResult(None, "invalid", text)


# ------------------------------------------------------------------
# 2) 유사도
# ------------------------------------------------------------------
def _cos(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0


def item_similarity(a: Item, b: Item, cfg: MatchConfig) -> Optional[float]:
    """특징이 하나도 없으면 None."""
    num, den = 0.0, 0.0
    if a.emb is not None and b.emb is not None:
        num += cfg.w_emb * _cos(a.emb, b.emb)
        den += cfg.w_emb
    if a.color is not None and b.color is not None:
        num += cfg.w_color * _cos(a.color, b.color)
        den += cfg.w_color
    return num / den if den > 0 else None


def sim_matrix(A: list, B: list, cfg: MatchConfig) -> np.ndarray:
    """특징이 없는 쌍은 1.0 (개수만으로 판단)."""
    M = np.ones((len(A), len(B)))
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            s = item_similarity(a, b, cfg)
            M[i, j] = 1.0 if s is None else s
    return M


def _hungarian(sim: np.ndarray, thr: float):
    """sim이 thr 이상인 쌍만 반환. (행, 열, 값) 리스트와 남은 행/열."""
    if sim.size == 0:
        return [], list(range(sim.shape[0])), list(range(sim.shape[1]))
    r, c = linear_sum_assignment(-sim)
    pairs = [(i, j, float(sim[i, j])) for i, j in zip(r, c) if sim[i, j] >= thr]
    mi = {p[0] for p in pairs}
    mj = {p[1] for p in pairs}
    return (pairs,
            [i for i in range(sim.shape[0]) if i not in mi],
            [j for j in range(sim.shape[1]) if j not in mj])


# ------------------------------------------------------------------
# 3) 방 단위 비교
# ------------------------------------------------------------------
@dataclass
class RoomReport:
    room: str
    ok: bool
    count_in: dict
    count_out: dict
    delta: dict                       # cls -> out - in
    missing: list                     # IN에는 있는데 OUT에서 못 찾은 Item
    extra: list                       # OUT에는 있는데 IN에서 못 찾은 Item (남의 옷 후보)
    missing_count_only: dict          # COUNT_ONLY 클래스의 모자란 개수
    extra_count_only: dict            # COUNT_ONLY 클래스의 남는 개수
    weak_matches: list                # [(in_uid, out_uid, sim)] 사람 확인 권장
    status: str = ""                  # ok | issue | no_out | no_in

    def to_dict(self) -> dict:
        return {"room": self.room, "status": self.status, "ok": self.ok,
                "count_in": self.count_in, "count_out": self.count_out,
                "delta": self.delta,
                "missing": [i.brief() for i in self.missing],
                "extra": [i.brief() for i in self.extra],
                "missing_count_only": self.missing_count_only,
                "extra_count_only": self.extra_count_only,
                "weak_matches": self.weak_matches}


def compare_room(b_in: Optional[Bundle], b_out: Optional[Bundle], cfg: MatchConfig,
                 room: str = "") -> RoomReport:
    room = room or (b_in.room if b_in else b_out.room)
    b_in = b_in or Bundle(room, [])
    b_out = b_out or Bundle(room, [])
    cin, cout = b_in.counts(), b_out.counts()
    delta = {c: cout.get(c, 0) - cin.get(c, 0) for c in set(cin) | set(cout)
             if cout.get(c, 0) != cin.get(c, 0)}

    missing, extra, weak = [], [], []
    miss_co, extra_co = {}, {}
    for cls in set(cin) | set(cout):
        ins = [i for i in b_in.items if i.cls == cls]
        outs = [i for i in b_out.items if i.cls == cls]
        if cls in COUNT_ONLY:
            d = len(outs) - len(ins)
            if d < 0:
                miss_co[cls] = -d
            elif d > 0:
                extra_co[cls] = d
            continue
        pairs, un_in, un_out = _hungarian(sim_matrix(ins, outs, cfg), cfg.match_thr)
        missing += [ins[i] for i in un_in]
        extra += [outs[j] for j in un_out]
        for i, j, s in pairs:
            if s < cfg.match_thr + cfg.weak_margin:
                weak.append((ins[i].uid, outs[j].uid, round(s, 3)))

    ok = not (missing or extra or miss_co or extra_co)
    status = "ok" if ok else "issue"
    if not b_out.items and b_in.items:
        status = "no_out"
    elif not b_in.items and b_out.items:
        status = "no_in"
    return RoomReport(room, ok, dict(cin), dict(cout), delta, missing, extra,
                      miss_co, extra_co, weak, status)


# ------------------------------------------------------------------
# 4) 방 사이 추정 (남의 옷의 주인 찾기)
# ------------------------------------------------------------------
@dataclass
class Suggestion:
    found_in_room: str          # 이 옷이 들어 있던 OUT 묶음의 호실
    item: Item
    best_room: Optional[str]    # 주인으로 추정되는 호실
    score: Optional[float]
    candidates: list            # [(호실, 점수)] 상위 3개
    confidence: str             # high | low | none

    def to_dict(self) -> dict:
        return {"found_in_room": self.found_in_room, "item": self.item.brief(),
                "best_room": self.best_room,
                "score": None if self.score is None else round(self.score, 3),
                "candidates": [(r, round(s, 3)) for r, s in self.candidates],
                "confidence": self.confidence}


def suggest_owners(reports: list, cfg: MatchConfig) -> list:
    """남은 옷(extra) 을 다른 방의 빠진 옷(missing) 과 클래스별로 짝짓기."""
    out = []
    classes = {i.cls for r in reports for i in r.extra + r.missing}
    for cls in classes:
        extras = [(r.room, i) for r in reports for i in r.extra if i.cls == cls]
        misses = [(r.room, i) for r in reports for i in r.missing if i.cls == cls]
        if not extras:
            continue
        if not misses:
            out += [Suggestion(er, it, None, None, [], "none") for er, it in extras]
            continue
        S = np.full((len(extras), len(misses)), -1.0)
        for a, (er, ei) in enumerate(extras):
            for b, (mr, mi) in enumerate(misses):
                if er == mr:        # 같은 방으로 돌려보내는 제안은 무의미
                    continue
                S[a, b] = sim_matrix([mi], [ei], cfg)[0, 0]
        pairs, _, un_ext = _hungarian(S, cfg.suggest_thr)
        assigned = {i: (j, s) for i, j, s in pairs}
        for a, (er, ei) in enumerate(extras):
            # 방별 최고 점수로 상위 후보 3개
            best_per_room = {}
            for b, (mr, _) in enumerate(misses):
                if S[a, b] >= 0:
                    best_per_room[mr] = max(best_per_room.get(mr, -1), S[a, b])
            cands = sorted(best_per_room.items(), key=lambda x: -x[1])[:3]
            if a in assigned:
                b, s = assigned[a]
                # 후보가 하나뿐이거나 2등과 차이가 크면 high
                gap = s - (cands[1][1] if len(cands) > 1 else 0)
                conf = "high" if (len(cands) == 1 or gap >= 0.05) else "low"
                out.append(Suggestion(er, ei, misses[b][0], s, cands, conf))
            else:
                out.append(Suggestion(er, ei, None, None, cands, "none"))
    return out


def suggest_count_flows(reports: list) -> list:
    """COUNT_ONLY 클래스(양말·속옷): 남는 방 → 모자란 방 후보."""
    flows = []
    for cls in COUNT_ONLY:
        surplus = {r.room: r.extra_count_only[cls] for r in reports if cls in r.extra_count_only}
        deficit = {r.room: r.missing_count_only[cls] for r in reports if cls in r.missing_count_only}
        for room, n in surplus.items():
            cand = [d for d in deficit if d != room]
            flows.append({"cls": cls, "cls_ko": CLASS_KO[cls], "found_in_room": room, "qty": n,
                          "candidate_rooms": cand,
                          "confidence": "high" if len(cand) == 1 else ("low" if cand else "none")})
    return flows


# ------------------------------------------------------------------
# 5) 전체 비교
# ------------------------------------------------------------------
@dataclass
class CompareResult:
    reports: list
    suggestions: list
    count_flows: list
    balance: dict            # cls -> 전체 delta 합 (모든 방이 촬영되었다면 0)
    only_in: list            # 입고만 있고 출고 촬영이 없는 호실
    only_out: list           # 출고만 있고 입고 기록이 없는 호실

    @property
    def all_ok(self) -> bool:
        return all(r.ok for r in self.reports) and not self.only_in and not self.only_out

    def to_dict(self) -> dict:
        return {"all_ok": self.all_ok,
                "reports": [r.to_dict() for r in self.reports],
                "suggestions": [s.to_dict() for s in self.suggestions],
                "count_flows": self.count_flows,
                "balance": self.balance,
                "only_in": self.only_in, "only_out": self.only_out}


def compare_all(ins: dict, outs: dict, cfg: Optional[MatchConfig] = None) -> CompareResult:
    """ins/outs: {호실: Bundle}"""
    cfg = cfg or MatchConfig()
    rooms = sorted(set(ins) | set(outs))
    reports = [compare_room(ins.get(r), outs.get(r), cfg, room=r) for r in rooms]
    bal = defaultdict(int)
    for r in reports:
        for c, d in r.delta.items():
            bal[c] += d
    return CompareResult(
        reports=reports,
        suggestions=suggest_owners(reports, cfg),
        count_flows=suggest_count_flows(reports),
        balance={c: v for c, v in bal.items() if v != 0},
        only_in=sorted(set(ins) - set(outs)),
        only_out=sorted(set(outs) - set(ins)),
    )


# ------------------------------------------------------------------
# 6) SQLite 저장
# ------------------------------------------------------------------
class Store:
    def __init__(self, path: str = "laundry.db"):
        self.con = sqlite3.connect(path, check_same_thread=False)
        self.con.executescript("""
        CREATE TABLE IF NOT EXISTS captures(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            day TEXT, stage TEXT, room TEXT,
            created TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS items(
            capture_id INTEGER, uid TEXT, cls TEXT, box TEXT, score REAL,
            emb BLOB, color BLOB, color_name TEXT,
            FOREIGN KEY(capture_id) REFERENCES captures(id));
        """)
        try:                                   # color_name 열이 없던 예전 DB 파일이면 열을 추가
            self.con.execute("ALTER TABLE items ADD COLUMN color_name TEXT")
        except sqlite3.OperationalError:
            pass

    @staticmethod
    def _b(v):
        return None if v is None else np.asarray(v, dtype=np.float32).tobytes()

    @staticmethod
    def _a(b):
        return None if b is None else np.frombuffer(b, dtype=np.float32).copy()

    def save_bundle(self, day: str, stage: str, bundle: Bundle) -> int:
        """같은 (날짜, 단계, 호실)은 덮어쓴다 (재촬영 대응)."""
        assert stage in ("IN", "OUT")
        cur = self.con.cursor()
        for (cid,) in cur.execute("SELECT id FROM captures WHERE day=? AND stage=? AND room=?",
                                  (day, stage, bundle.room)).fetchall():
            cur.execute("DELETE FROM items WHERE capture_id=?", (cid,))
            cur.execute("DELETE FROM captures WHERE id=?", (cid,))
        cur.execute("INSERT INTO captures(day,stage,room) VALUES(?,?,?)", (day, stage, bundle.room))
        cid = cur.lastrowid
        for n, it in enumerate(bundle.items):
            cur.execute("INSERT INTO items(capture_id,uid,cls,box,score,emb,color,color_name) VALUES(?,?,?,?,?,?,?,?)",
                        (cid, it.uid or f"{bundle.room}-{stage}-{n}", it.cls,
                         json.dumps(list(map(float, it.box))) if it.box is not None else None,
                         float(it.score), self._b(it.emb), self._b(it.color), it.color_name or ""))
        self.con.commit()
        return cid

    def load_bundles(self, day: str, stage: str) -> dict:
        out = {}
        for cid, room in self.con.execute(
                "SELECT id, room FROM captures WHERE day=? AND stage=?", (day, stage)).fetchall():
            items = []
            for uid, cls, box, score, emb, color, cname in self.con.execute(
                    "SELECT uid,cls,box,score,emb,color,color_name FROM items WHERE capture_id=?", (cid,)):
                items.append(Item(cls, self._a(emb), self._a(color),
                                  tuple(json.loads(box)) if box else None, score, uid, cname or ""))
            out[room] = Bundle(room, items)
        return out


# ------------------------------------------------------------------
# 7) 사람이 읽는 보고서  ("빠짐: 초록 하의 1" 형식)
# ------------------------------------------------------------------
def _count_labels(items) -> str:
    c = Counter(i.label for i in items)
    return ", ".join(f"{k} {n}" if n > 1 else k for k, n in c.items())


def format_report(res: CompareResult, only_problems: bool = True) -> str:
    """compare_all 결과를 사감·작업자가 읽는 문장으로. 문제가 없으면 한 줄."""
    owner_of = {id(s.item): s for s in res.suggestions}
    lines = []
    for r in res.reports:
        if r.ok and only_problems:
            continue
        if r.status == "no_out":
            lines.append(f"[{r.room}호] 출고 사진이 없습니다 (입고 {sum(r.count_in.values())}벌)")
            continue
        if r.status == "no_in":
            lines.append(f"[{r.room}호] 입고 기록이 없습니다 (출고 {sum(r.count_out.values())}벌)")
            continue
        lines.append(f"[{r.room}호] 확인 필요" if not r.ok else f"[{r.room}호] 이상 없음")
        if r.missing:
            lines.append(f"   빠짐: {_count_labels(r.missing)}")
        for cls, n in r.missing_count_only.items():
            lines.append(f"   빠짐: {CLASS_KO[cls]} {n}개 (개수만 비교)")
        for it in r.extra:
            s = owner_of.get(id(it))
            if s is not None and s.best_room:
                tail = f" → {s.best_room}호 것으로 추정 (유사도 {s.score:.2f}, {'신뢰 높음' if s.confidence == 'high' else '신뢰 낮음: 사람이 확인'})"
            elif s is not None and s.candidates:
                tail = " → 주인 후보: " + ", ".join(f"{rm}호({sc:.2f})" for rm, sc in s.candidates) + " (확신 낮음)"
            else:
                tail = " → 주인을 찾지 못함 (다른 방에서 빠진 옷이 없음)"
            lines.append(f"   남음: {it.label}{tail}")
        for cls, n in r.extra_count_only.items():
            f = next((f for f in res.count_flows if f["found_in_room"] == r.room and f["cls"] == cls), None)
            cand = f" → 후보 {', '.join(x + '호' for x in f['candidate_rooms'])}" if f and f["candidate_rooms"] else ""
            lines.append(f"   남음: {CLASS_KO[cls]} {n}개{cand}")
        if r.weak_matches:
            lines.append(f"   ※ 같은 옷인지 애매한 쌍 {len(r.weak_matches)}개 (사람이 확인하면 좋음)")
    if res.only_in:
        lines.append(f"출고 촬영이 없는 호실: {', '.join(res.only_in)}")
    if res.only_out:
        lines.append(f"입고 기록이 없는 호실: {', '.join(res.only_out)}")
    if res.balance:
        lines.append("⚠ 전체 개수가 맞지 않음(촬영 누락/오검출 의심): " +
                     ", ".join(f"{CLASS_KO.get(c, c)} {v:+d}" for c, v in res.balance.items()))
    if not lines:
        lines.append("모든 호실 이상 없음")
    return "\n".join(lines)

