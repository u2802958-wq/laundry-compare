"use strict";
const $ = (s) => document.querySelector(s);
const COLORS = { top: "#e4572e", bottom: "#2e6fd8", outer: "#7b3fb5", sock: "#ff9f1c", underwear: "#d6336c", towel: "#f2c80f", other: "#555" };
const MOTION_THR = 4.0;      // 프레임 간 평균 밝기 차이(0~255). 이보다 작으면 '정지'
const SAMPLE_MS = 250;       // 정지 판정 주기
const LIVE_MS = 800;         // 실시간 박스 갱신 주기

const S = { stage: "IN", status: null, settings: { n_frames: 15 }, classes: [], ko: {}, rooms: [] };
// 촬영 흐름: step "room"(호실 정하기) → "count"(옷 묶음 세기·추가)
const SESS = { step: "room", room: "", stage: "IN", replace: false, total: 0 };

async function api(path, opt = {}) {
  const r = await fetch(path, opt);
  const t = await r.text();
  let j = null; try { j = JSON.parse(t); } catch { /* 텍스트 응답 */ }
  if (!r.ok) throw new Error((j && j.detail) || "요청을 처리하지 못했어요. 잠시 후 다시 시도해 주세요.");
  return j;
}
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const sw = (cls) => `<span class="sw" style="background:${COLORS[cls] || "#555"}"></span>`;

// ---------------- 공통 ----------------
async function init() {
  S.status = await api("/api/status");
  S.settings = S.status.settings;
  S.classes = S.status.classes.map((c) => c.key);
  S.status.classes.forEach((c) => { S.ko[c.key] = c.ko; });
  S.rooms = S.status.rooms;
  $("#today").textContent = S.status.today;
  $("#resDay").value = S.status.today;
  $("#modeBadge").hidden = !S.status.simple_mode;
  $("#addCls").innerHTML = S.classes.map((c) => `<option value="${c}">${S.ko[c]}</option>`).join("");
  $("#roomSel").innerHTML = `<option value="">호실 선택</option>` + S.rooms.map((x) => `<option value="${x}">${x}호</option>`).join("");
  renderLiveCounts([]);
  fillSettings();
  goRoomStep();
  loadSaved();
  $("#camBtn").disabled = false;
}

document.querySelectorAll("[data-stage]").forEach((b) => b.addEventListener("click", () => {
  S.stage = b.dataset.stage;
  document.querySelectorAll("[data-stage]").forEach((x) => x.classList.toggle("on", x === b));
  // 옷 세는 중이면 같은 호실을 유지한 채 단계만 바꾼다 (저장된 기록은 그대로)
  if (SESS.step === "count" && SESS.room) {
    startCount(SESS.room, false);
    $("#camMsg").textContent = `${SESS.room}호 ${stageKo(S.stage)}로 바꿨어요.`;
  } else goRoomStep();
}));
document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll("[data-view]").forEach((x) => x.classList.toggle("on", x === b));
  ["capture", "result", "settings"].forEach((v) => { $("#view-" + v).hidden = v !== b.dataset.view; });
  if (b.dataset.view === "result") runCompare();
}));
const stageKo = (s) => (s === "IN" ? "입고 IN" : "출고 OUT");

// ---------------- 카메라 · 정지 판정 ----------------
const CAM = { stream: null, frames: [], prev: null, sampleTimer: 0, liveTimer: 0, liveBusy: false, boxes: [], boxW: 1 };
const video = $("#video"), overlay = $("#overlay");
const small = document.createElement("canvas"); small.width = 80; small.height = 45;
const grab = document.createElement("canvas");

$("#camBtn").addEventListener("click", async () => {
  if (CAM.stream) return stopCam();
  try {
    CAM.stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment", width: { ideal: 1920 }, height: { ideal: 1080 } }, audio: false });
  } catch (e) {
    $("#camMsg").textContent = "카메라를 켜지 못했어요. 브라우저의 카메라 권한을 허용해 주세요.";
    return;
  }
  video.srcObject = CAM.stream;
  await video.play();
  $("#camEmpty").hidden = true;
  $("#camBtn").textContent = "카메라 끄기";
  $("#camMsg").textContent = "";
  CAM.frames = []; CAM.prev = null;
  ["#readRoomBtn", "#readRoomBtn2", "#readRoomBtn3"].forEach((id) => { $(id).disabled = false; });
  CAM.sampleTimer = setInterval(sampleFrame, SAMPLE_MS);
  CAM.liveTimer = setInterval(liveDetect, LIVE_MS);
  requestAnimationFrame(drawOverlay);
});

function stopCam() {
  CAM.stream.getTracks().forEach((t) => t.stop());
  CAM.stream = null; video.srcObject = null;
  clearInterval(CAM.sampleTimer); clearInterval(CAM.liveTimer);
  CAM.frames = []; CAM.boxes = [];
  $("#camEmpty").hidden = false;
  $("#camBtn").textContent = "카메라 켜기";
  $("#shootBtn").disabled = true;
  ["#readRoomBtn", "#readRoomBtn2", "#readRoomBtn3"].forEach((id) => { $(id).disabled = true; });
  setState($("#stabState"), "", "카메라 꺼짐");
  overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height);
  renderLiveCounts([]);
}

function setState(el, cls, text) { el.className = "state " + cls; el.textContent = text; }

function sampleFrame() {
  if (!video.videoWidth || !S.settings) return;
  const g = small.getContext("2d", { willReadFrequently: true });
  g.drawImage(video, 0, 0, small.width, small.height);
  const d = g.getImageData(0, 0, small.width, small.height).data;
  const lum = new Float32Array(small.width * small.height);
  for (let i = 0; i < lum.length; i++) lum[i] = 0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2];
  let diff = 0;
  if (CAM.prev) { for (let i = 0; i < lum.length; i++) diff += Math.abs(lum[i] - CAM.prev[i]); diff /= lum.length; }
  CAM.prev = lum;
  const N = S.settings.n_frames;
  if (CAM.prev && diff > MOTION_THR) {
    CAM.frames = [];
    setState($("#stabState"), "measuring", "움직임 감지 · 멈춰 주세요");
  } else {
    const scale = Math.min(1, 1280 / video.videoWidth);
    grab.width = Math.round(video.videoWidth * scale); grab.height = Math.round(video.videoHeight * scale);
    grab.getContext("2d").drawImage(video, 0, 0, grab.width, grab.height);
    grab.toBlob((b) => { if (b) { CAM.frames.push(b); if (CAM.frames.length > N) CAM.frames.shift(); updateStab(); } }, "image/jpeg", 0.85);
  }
  $("#shootBtn").disabled = CAM.frames.length === 0 || SESS.step !== "count";
}

function updateStab() {
  const N = S.settings.n_frames, k = CAM.frames.length;
  if (k >= N) setState($("#stabState"), "stable", `안정됨 · ${k}/${N}`);
  else setState($("#stabState"), "measuring", `측정 중 · ${k}/${N}`);
  $("#shootBtn").disabled = k === 0 || SESS.step !== "count";
}

async function liveDetect() {
  if (CAM.liveBusy || !video.videoWidth || SESS.step !== "count") return;
  CAM.liveBusy = true;
  try {
    const c = document.createElement("canvas");
    const scale = Math.min(1, 640 / video.videoWidth);
    c.width = Math.round(video.videoWidth * scale); c.height = Math.round(video.videoHeight * scale);
    c.getContext("2d").drawImage(video, 0, 0, c.width, c.height);
    const blob = await new Promise((res) => c.toBlob(res, "image/jpeg", 0.7));
    const fd = new FormData(); fd.append("image", blob, "f.jpg");
    const r = await api("/api/detect", { method: "POST", body: fd });
    CAM.boxes = r.boxes; CAM.boxW = r.w;
    renderLiveCounts(r.boxes);
  } catch { /* 다음 주기에 다시 */ }
  CAM.liveBusy = false;
}

function drawOverlay() {
  if (!CAM.stream) return;
  const W = video.videoWidth, H = video.videoHeight;
  if (W) {
    if (overlay.width !== W) { overlay.width = W; overlay.height = H; }
    const g = overlay.getContext("2d");
    g.clearRect(0, 0, W, H);
    if (SESS.step === "room") drawRoi(g, W, H, W / (overlay.clientWidth || W));
    const k = W / CAM.boxW;
    const px = W / (overlay.clientWidth || W);
    if (SESS.step === "count") CAM.boxes.forEach((b) => drawBox(g, b.box.map((v) => v * k), b.cls, `${S.ko[b.cls]} ${b.score.toFixed(2)}`, false, px));
  }
  requestAnimationFrame(drawOverlay);
}

function drawRoi(g, W, H, px) {
  const [x0, y0, x1, y1] = S.status.roi;
  const lw = 2 * px;
  g.lineWidth = lw; g.setLineDash([lw * 5, lw * 4]);
  g.strokeStyle = "#000"; g.strokeRect(x0 * W, y0 * H, (x1 - x0) * W, (y1 - y0) * H);
  g.strokeStyle = "#fff"; g.lineDashOffset = lw * 4; g.strokeRect(x0 * W, y0 * H, (x1 - x0) * W, (y1 - y0) * H);
  g.setLineDash([]); g.lineDashOffset = 0;
  label(g, "바구니의 호실 표시를 이 구역 안에", x0 * W + lw, y0 * H + lw, "#fff", "#000", px);
}

// px: 캔버스 픽셀 / 화면 픽셀. 사진 크기와 상관없이 글씨가 화면에서 13px 로 보이게
function label(g, text, x, y, bg, fg, px) {
  const fs = Math.round(13 * px);
  g.font = `600 ${fs}px Pretendard, -apple-system, "Apple SD Gothic Neo", "Malgun Gothic", sans-serif`;
  const tw = g.measureText(text).width;
  g.fillStyle = bg; g.fillRect(x, y, tw + fs * 0.6, fs * 1.4);
  g.fillStyle = fg; g.fillText(text, x + fs * 0.3, y + fs * 1.05);
}

function drawBox(g, box, cls, text, selected, px) {
  const [x1, y1, x2, y2] = box, lw = 2 * px;
  g.lineWidth = selected ? lw * 2.2 : lw;
  g.strokeStyle = COLORS[cls] || "#555";
  if (selected) g.setLineDash([lw * 4, lw * 2]);
  g.strokeRect(x1, y1, x2 - x1, y2 - y1);
  g.setLineDash([]);
  label(g, text, x1, Math.max(0, y1 - 13 * px * 1.4), COLORS[cls] || "#555", cls === "towel" || cls === "sock" ? "#000" : "#fff", px);
}

function countBy(items) { const c = {}; items.forEach((i) => { c[i.cls] = (c[i.cls] || 0) + 1; }); return c; }

function renderLiveCounts(boxes) {
  const c = countBy(boxes);
  const rows = S.classes.map((k) => `<tr><td>${sw(k)}${S.ko[k]}</td><td class="num">${c[k] || 0}</td></tr>`).join("");
  $("#liveCounts").innerHTML = `<tr><th>종류</th><th class="num">개수</th></tr>${rows}<tr><th>합계</th><th class="num">${boxes.length}</th></tr>`;
}

// ---------------- 1. 호실 정하기 ----------------
function goRoomStep() {
  SESS.step = "room"; SESS.stage = S.stage;
  document.querySelectorAll(".stageName").forEach((e) => { e.textContent = stageKo(S.stage); });
  $("#stepRoom").hidden = false; $("#stepCount").hidden = true;
  $("#review").hidden = true; closeNext();
  $("#liveTitle").textContent = "실시간 화면 · 호실 표시 비추기";
  CAM.boxes = []; renderLiveCounts([]);
  $("#shootBtn").disabled = true;
  checkRoom();
}

function grabBlob(maxW = 1920, q = 0.9) {
  const c = document.createElement("canvas");
  const k = Math.min(1, maxW / video.videoWidth);
  c.width = Math.round(video.videoWidth * k); c.height = Math.round(video.videoHeight * k);
  c.getContext("2d").drawImage(video, 0, 0, c.width, c.height);
  return new Promise((res) => c.toBlob(res, "image/jpeg", q));
}

// 카메라로 호실을 읽을 때: 흔들림·초점에 대비해 0.25초 간격으로 4장을 찍어 보낸다
async function grabBurst(n = 4, gap = 250) {
  const out = [];
  for (let i = 0; i < n; i++) {
    if (i) await new Promise((res) => setTimeout(res, gap));
    if (video.videoWidth) out.push(await grabBlob(1920, 0.92));
  }
  return out;
}
function roomForm(blobs) {
  const fd = new FormData();
  [].concat(blobs).forEach((b, i) => fd.append("images", b, `room${i}.jpg`));
  return fd;
}
function showTried(blobs, r) {
  const b = [].concat(blobs)[r.frame || 0];
  if (!b) return "";
  return `<div class="tried"><img src="${URL.createObjectURL(b)}" alt="호실 읽기에 쓴 사진"><span class="muted">읽으려 한 사진이에요. 호실 스티커가 점선 구역 안에 또렷하게 보이는지 확인해 주세요${r.tried > 1 ? ` (${r.tried}장 시도)` : ""}.</span></div>`;
}
async function readRoom(blobs) {
  $("#roomInfo").textContent = "호실을 읽는 중이에요… 글씨 방향이 다르면 사진을 돌려 가며 읽어서 몇 초 걸릴 수 있어요.";
  const fd = roomForm(blobs);
  try {
    const r = await api("/api/room/read", { method: "POST", body: fd });
    $("#roomSel").value = r.room || "";
    $("#roomInfo").innerHTML = roomInfoHtml(r) + (!r.room || r.confirm ? showTried(blobs, r) : "");
    checkRoom();
  } catch (e) { $("#roomInfo").textContent = e.message; }
}
function roomInfoHtml(r) {
    let info;
    if (r.room) {
      $("#roomSel").value = r.room;
      info = r.confirm
        ? `<span class="need">호실 확인</span> · ${esc(r.room)}호로 읽었어요 (확신도 ${Number(r.score).toFixed(2)}). 맞는지 확인해 주세요.`
        : `${esc(r.room)}호로 읽었어요 (확신도 ${Number(r.score).toFixed(2)}).`;
      if (r.rotation) info += ` 사진을 ${r.rotation}° 돌려서 읽었어요.`;
    } else {
      info = `<span class="need">호실을 직접 선택</span> · 호실을 읽지 못했어요.`;
      if (r.suggest) info += ` 보정 후보는 ${esc(r.suggest)}호예요 (확정하지 않았어요).`;
      if (r.raw) info += ` 읽힌 글자: "${esc(r.raw)}"`;
      if (r.error) info += ` (${esc(r.error)})`;
    }
    return info;
}

// 옷 세기 중이나 다음 행동 창에서 바로 호실 읽기: 확실하면 그 호실로 바로 넘어가고, 애매하면 호실 정하기 화면에 결과를 보여 준다
async function quickRead(blobs) {
  if (!blobs || !blobs.length) return;
  $("#camMsg").textContent = "호실을 읽는 중이에요… 글씨 방향이 다르면 사진을 돌려 가며 읽어서 몇 초 걸릴 수 있어요.";
  const fd = roomForm(blobs);
  try {
    const r = await api("/api/room/read", { method: "POST", body: fd });
    if (r.room && !r.confirm) {
      jumpRoom(r.room);
      $("#camMsg").textContent = `${r.room}호로 읽어서 넘어왔어요 (확신도 ${Number(r.score).toFixed(2)}${r.rotation ? `, ${r.rotation}° 돌려서 읽음` : ""}). 옷더미를 비춰 주세요.`;
      return;
    }
    closeNext(); $("#review").hidden = true;
    goRoomStep();
    if (r.room) $("#roomSel").value = r.room;
    $("#roomInfo").innerHTML = roomInfoHtml(r) + showTried(blobs, r);
    checkRoom();
    $("#camMsg").textContent = "";
  } catch (e) { $("#camMsg").textContent = e.message; }
}
const camBlob = async () => { if (!video.videoWidth) return null; $("#camMsg").textContent = "흔들리지 않게 잠시 들고 있어 주세요…"; return grabBurst(); };
["#readRoomBtn2", "#readRoomBtn3"].forEach((id) => $(id).addEventListener("click", async () => quickRead(await camBlob())));
["#roomFile2", "#roomFile3"].forEach((id) => $(id).addEventListener("change", (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) quickRead([f]); }));
$("#readRoomBtn").addEventListener("click", async () => {
  if (!video.videoWidth) return;
  $("#roomInfo").textContent = "흔들리지 않게 잠시 들고 있어 주세요…";
  readRoom(await grabBurst());
});
$("#roomFile").addEventListener("change", (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) readRoom(f); });
$("#roomSel").addEventListener("change", checkRoom);

async function checkRoom() {
  const room = $("#roomSel").value;
  $("#startRoomBtn").disabled = !room;
  $("#roomExisting").innerHTML = "";
  if (!room) return;
  try {
    const r = await api(`/api/room?room=${room}&stage=${S.stage}`);
    if (r.total > 0 && $("#roomSel").value === room) {
      $("#roomExisting").innerHTML = `<div class="notice info">오늘 ${room}호 ${stageKo(S.stage)} 기록이 이미 있어요 (${r.total}벌, 묶음 ${r.shots.length}개).
        <div><label class="chk"><input type="radio" name="exist" value="append" checked> 이어서 추가</label></div>
        <div><label class="chk"><input type="radio" name="exist" value="replace"> 처음부터 다시 찍기 (첫 묶음을 추가할 때 기존 기록을 지워요)</label></div></div>`;
    }
  } catch { /* 표시만 생략 */ }
}

$("#startRoomBtn").addEventListener("click", () => {
  const room = $("#roomSel").value;
  if (!room) return;
  const ex = document.querySelector('input[name="exist"]:checked');
  startCount(room, !!ex && ex.value === "replace");
});

// ---------------- 2. 옷 묶음 세기 ----------------
async function startCount(room, replace) {
  SESS.step = "count"; SESS.room = room; SESS.stage = S.stage; SESS.replace = replace;
  LAST.data = null;
  document.querySelectorAll(".stageName").forEach((e) => { e.textContent = stageKo(S.stage); });
  $("#stepRoom").hidden = true; $("#stepCount").hidden = false;
  $("#review").hidden = true; closeNext();
  $("#curRoom").textContent = room + "호";
  $("#liveTitle").textContent = `실시간 화면 · ${room}호 옷더미`;
  CAM.frames = []; if (CAM.stream) updateStab();
  if (replace) renderRoomTotal({ total: 0, counts: {}, shots: [] }, "처음부터 다시 찍어요. 첫 묶음을 추가하면 기존 기록이 지워져요.");
  else renderRoomTotal(await api(`/api/room?room=${room}&stage=${SESS.stage}`));
}
$("#changeRoomBtn").addEventListener("click", goRoomStep);

function renderRoomTotal(r, note) {
  SESS.total = r.total;
  const rows = S.classes.filter((k) => r.counts[k]).map((k) => `<tr><td>${sw(k)}${S.ko[k]}</td><td class="num">${r.counts[k]}</td></tr>`).join("");
  $("#roomTotal").innerHTML = `<tr><th>종류</th><th class="num">개수</th></tr>${rows || `<tr><td colspan="2" class="muted">${note || "아직 저장된 옷이 없어요."}</td></tr>`}` +
    `<tr><th>합계 · 묶음 ${r.shots.length}개</th><th class="num">${r.total}</th></tr>`;
  $("#undoBtn").disabled = !r.shots.length || SESS.replace;
}

$("#undoBtn").addEventListener("click", async () => {
  try {
    const r = await api("/api/shot/undo", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ room: SESS.room, stage: SESS.stage }) });
    renderRoomTotal(r);
    if (r.removed_shot === LAST.shot) { LAST.data = null; $("#review").hidden = true; closeNext(); }
    $("#camMsg").textContent = `${SESS.room}호에서 묶음 ${r.removed_shot}을(를) 뺐어요.`;
    loadSaved();
  } catch (e) { $("#camMsg").textContent = e.message; }
});

$("#shootBtn").addEventListener("click", () => {
  const n = CAM.frames.length, N = S.settings.n_frames;
  shoot(CAM.frames.slice(-N), n < N ? `정지 프레임 ${n}장으로 확정했어요 (목표 ${N}장).` : "");
});
$("#fileIn").addEventListener("change", (e) => {
  const files = [...e.target.files];
  e.target.value = "";
  if (files.length && SESS.step === "count") shoot(files, files.length < 3 ? `사진 ${files.length}장으로 확정했어요.` : "");
});

// '이 묶음 확정' = 분석하고 곧바로 그 호실에 저장한다. 고칠 게 있으면 저장 뒤 '이 묶음 고치기'.
const LAST = { data: null, blob: null, shot: null };
async function shoot(blobs, note) {
  $("#shootBtn").disabled = true;
  $("#camMsg").textContent = "분석하고 저장하는 중이에요…";
  const fd = new FormData();
  fd.append("stage", SESS.stage);
  blobs.forEach((b, i) => fd.append("frames", b, `f${i}.jpg`));
  try {
    const r = await api("/api/capture", { method: "POST", body: fd });
    const saved = await saveShot(r.draft_id, r.items, null);
    LAST.data = r; LAST.blob = blobs[r.frame_index]; LAST.shot = saved.added.shot;
    $("#camMsg").textContent = note;
    showNext(saved, r);
    const st = r.stability;
  } catch (e) {
    $("#camMsg").textContent = e.message;
  }
  $("#shootBtn").disabled = CAM.frames.length === 0 || SESS.step !== "count";
}

async function saveShot(draftId, items, replaceShot) {
  const r = await api("/api/shot", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ draft_id: draftId, room: SESS.room, replace: SESS.replace && replaceShot === null,
      replace_shot: replaceShot, items: items.map((i) => ({ cls: i.cls, box: i.box, score: i.score })) }),
  });
  SESS.replace = false;
  renderRoomTotal(r);
  await loadSaved();
  return r;
}

const parts = (o) => Object.entries(o).map(([k, v]) => `${S.ko[k]} ${v}`).join(", ") || "옷 없음";
// 묶음을 저장하면 화면 가운데에 다음 행동 창을 띄운다
const otherStage = (st) => (st === "IN" ? "OUT" : "IN");
function nextRoom(after) {
  const done = new Set(Object.keys((S.captured || {})[SESS.stage] || {}));
  const i = S.rooms.indexOf(after);
  const order = [...S.rooms.slice(i + 1), ...S.rooms.slice(0, i + 1)];
  return order.find((x) => x !== after && !done.has(x)) || null;
}
function closeNext() { const d = $("#nextPanel"); if (d.open) d.close(); }
function showNext(r, cap) {
  const st = cap && cap.stability;
  const check = st && (st.unstable || st.reasons.length || !st.rep_matches_mode);
  $("#nextTitle").innerHTML = `${r.room}호 ${stageKo(r.stage)} · 묶음 ${r.added.shot} 저장했어요` + (check ? ` <span class="state check">확인 필요</span>` : "");
  $("#nextMsg").innerHTML = `이번 묶음: ${parts(r.added.counts)} (${r.added.total}벌)<br>${r.room}호 합계: <b>${r.total}벌</b> (${parts(r.counts)}) · 묶음 ${r.shots.length}개` +
    (check ? `<br><span class="need">개수가 불안정할 수 있어요. '이 묶음 고치기'로 박스를 확인해 주세요.</span>` : "");
  $("#sameRoomLbl").textContent = `${r.room}호 계속 찍기`;
  const nx = nextRoom(r.room);
  $("#nextRoomBtn").dataset.room = nx || "";
  $("#nextRoomBtn").disabled = !nx;
  $("#nextRoomLbl").textContent = nx ? `다음 호실 ${nx}호로` : "다음 호실 없음";
  $("#nextRoomSub").textContent = nx ? `${stageKo(SESS.stage)}을 아직 안 찍은 호실 중 다음이에요` : `모든 호실의 ${stageKo(SESS.stage)}을 찍었어요`;
  const os = otherStage(SESS.stage);
  $("#swapStageLbl").textContent = `${r.room}호 ${stageKo(os)} 찍기`;
  $("#swapStageSub").textContent = `같은 호실 그대로, ${stageKo(os)} 단계로 바꿔요`;
  $("#editShotBtn").hidden = !LAST.data;
  $("#editShotBtn").classList.toggle("primary", !!check);
  $("#sameRoomBtn").classList.toggle("primary", !check);
  $("#nextRoomSel").innerHTML = `<option value="">호실 선택</option>` + S.rooms.filter((x) => x !== r.room).map((x) => `<option value="${x}">${x}호</option>`).join("");
  $("#pickRoomBtn").disabled = true;
  const d = $("#nextPanel");
  if (!d.open) d.showModal();
  (check ? $("#editShotBtn") : $("#sameRoomBtn")).focus();
}

// ---------------- 묶음 확인 · 박스 편집 ----------------
const RV = { data: null, img: null, items: [], sel: -1, adding: false, drag: null };
const rvCanvas = $("#rvCanvas");

function openReview() {
  const data = LAST.data, blob = LAST.blob;
  if (!data) return;
  RV.data = data; RV.items = data.items.map((d) => ({ ...d })); RV.sel = -1; RV.adding = false;
  const img = new Image();
  img.onload = () => {
    RV.img = img;
    rvCanvas.width = data.w; rvCanvas.height = data.h;
    requestAnimationFrame(drawReview);
  };
  img.src = URL.createObjectURL(blob);
  $("#review").hidden = false;
  $("#rvTitle").textContent = `${SESS.room}호 ${stageKo(SESS.stage)} · 묶음 ${LAST.shot} 고치기`;
  $("#saveMsg").textContent = "";
  $("#addShotBtn").disabled = false;
  renderReviewInfo();
  setAdding(false);
  setTimeout(() => $("#review").scrollIntoView({ behavior: "smooth", block: "start" }), 50);
}

function drawReview() {
  if (!RV.img) return;
  const g = rvCanvas.getContext("2d"), W = rvCanvas.width, px = W / (rvCanvas.clientWidth || W);
  g.drawImage(RV.img, 0, 0, W, rvCanvas.height);
  RV.items.forEach((it, i) => drawBox(g, it.box, it.cls, `${i + 1} ${it.color_name ? it.color_name + " " : ""}${S.ko[it.cls]}`, i === RV.sel, px));
  if (RV.drag) {
    const [x1, y1, x2, y2] = RV.drag;
    g.lineWidth = 2 * px; g.setLineDash([8 * px, 6 * px]); g.strokeStyle = "#fff";
    g.strokeRect(x1, y1, x2 - x1, y2 - y1); g.setLineDash([]);
  }
}

function renderReviewInfo() {
  const st = RV.data.stability, cur = countBy(RV.items);
  const notes = [];
  const unstable = st.unstable || st.reasons.length > 0;
  if (unstable) {
    notes.push(`<div class="notice bad"><b>확인 필요 (개수 불안정)</b> · 박스를 직접 추가하거나 삭제해 개수를 맞춰 주세요.<ul>${st.reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul></div>`);
  }
  if (!st.rep_matches_mode) notes.push(`<div class="notice">대표 사진의 박스 수가 최빈값과 달라요. 박스를 확인해 주세요.</div>`);
  if (S.status.simple_mode) notes.push(`<div class="notice">간이 비교 모드예요. 종류·색 이름·개수로만 비교해요.</div>`);
  $("#rvNotice").innerHTML = notes.join("");
  setState($("#rvState"), unstable ? "check" : "stable", unstable ? "확인 필요" : `안정됨 · 프레임 ${RV.data.n_frames}장`);
  const rows = S.classes.map((k) => {
    const m = st.mode[k] || 0, c = cur[k] || 0;
    if (!m && !c) return "";
    return `<tr class="${m !== c ? "diff" : ""}"><td>${sw(k)}${S.ko[k]}</td><td class="num">${m}</td><td class="num">${c}</td></tr>`;
  }).join("");
  $("#rvCounts").innerHTML = `<tr><th>종류</th><th class="num">최빈값</th><th class="num">저장할 박스</th></tr>${rows || `<tr><td colspan="3" class="muted">감지된 옷이 없어요.</td></tr>`}` +
    `<tr><th>합계</th><th class="num">${Object.values(st.mode).reduce((a, b) => a + b, 0)}</th><th class="num">${RV.items.length}</th></tr>` +
    `<tr><td colspan="3" class="muted">프레임별 총개수: ${st.totals.join(", ")}</td></tr>`;
}

function canvasPt(e) {
  const r = rvCanvas.getBoundingClientRect();
  return [(e.clientX - r.left) * rvCanvas.width / r.width, (e.clientY - r.top) * rvCanvas.height / r.height];
}
rvCanvas.addEventListener("pointerdown", (e) => {
  const [x, y] = canvasPt(e);
  if (RV.adding) { RV.drag = [x, y, x, y]; rvCanvas.setPointerCapture(e.pointerId); return; }
  // 작은 박스가 위에 오도록 넓이순으로 찾기
  const hits = RV.items.map((it, i) => ({ i, a: (it.box[2] - it.box[0]) * (it.box[3] - it.box[1]), it }))
    .filter(({ it }) => x >= it.box[0] && x <= it.box[2] && y >= it.box[1] && y <= it.box[3]).sort((a, b) => a.a - b.a);
  RV.sel = hits.length ? hits[0].i : -1;
  $("#delBoxBtn").disabled = RV.sel < 0;
  if (RV.sel >= 0) $("#addCls").value = RV.items[RV.sel].cls;
  $("#editHint").textContent = RV.sel >= 0 ? `${RV.sel + 1}번 박스를 골랐어요. 종류를 바꾸거나 삭제할 수 있어요.` : "박스를 누르면 선택돼요.";
  drawReview();
});
rvCanvas.addEventListener("pointermove", (e) => {
  if (!RV.drag) return;
  const [x, y] = canvasPt(e); RV.drag[2] = x; RV.drag[3] = y; drawReview();
});
rvCanvas.addEventListener("pointerup", () => {
  if (!RV.drag) return;
  const [a, b, c, d] = RV.drag; RV.drag = null;
  const box = [Math.min(a, c), Math.min(b, d), Math.max(a, c), Math.max(b, d)].map((v) => Math.round(v));
  if (box[2] - box[0] > 8 && box[3] - box[1] > 8) {
    RV.items.push({ cls: $("#addCls").value, box, score: 1, color_name: "", manual: true });
    RV.sel = RV.items.length - 1;
    $("#delBoxBtn").disabled = false;
  }
  setAdding(false);
  drawReview(); renderReviewInfo();
});
function setAdding(on) {
  RV.adding = on;
  $("#addBoxBtn").classList.toggle("on", on);
  $("#addBoxBtn").textContent = on ? "추가 취소" : "박스 추가";
  if (on) $("#editHint").textContent = "사진 위를 끌어서 박스를 그려 주세요. 종류는 옆에서 골라요."
  else $("#editHint").textContent = RV.sel >= 0 ? `${RV.sel + 1}번 박스를 골랐어요. 종류를 바꾸거나 삭제할 수 있어요.` : "박스를 누르면 선택돼요.";
}
$("#addBoxBtn").addEventListener("click", () => setAdding(!RV.adding));
$("#addCls").addEventListener("change", () => {
  if (RV.sel >= 0 && !RV.adding) { RV.items[RV.sel].cls = $("#addCls").value; drawReview(); renderReviewInfo(); }
});
$("#delBoxBtn").addEventListener("click", () => {
  if (RV.sel < 0) return;
  RV.items.splice(RV.sel, 1); RV.sel = -1;
  $("#delBoxBtn").disabled = true; $("#editHint").textContent = "박스를 삭제했어요.";
  drawReview(); renderReviewInfo();
});
$("#cancelShotBtn").addEventListener("click", () => { $("#review").hidden = true; });
$("#editShotBtn").addEventListener("click", () => { closeNext(); openReview(); });

$("#addShotBtn").addEventListener("click", async () => {
  $("#addShotBtn").disabled = true;
  try {
    const r = await saveShot(RV.data.draft_id, RV.items, LAST.shot);
    r.added.shot = LAST.shot;
    $("#review").hidden = true;
    showNext(r, null);
    $("#nextTitle").innerHTML = `${r.room}호 ${stageKo(r.stage)} · 묶음 ${LAST.shot} 고친 내용 저장했어요`;
  } catch (e) {
    $("#saveMsg").textContent = e.message;
    $("#addShotBtn").disabled = false;
  }
});
$("#sameRoomBtn").addEventListener("click", () => {
  closeNext(); $("#review").hidden = true; CAM.frames = []; if (CAM.stream) updateStab();
  $("#camMsg").textContent = "센 옷은 치우고 다음 묶음을 비춰 주세요.";
});
function jumpRoom(room) {
  if (!room) return;
  closeNext(); $("#review").hidden = true;
  $("#roomSel").value = room; $("#roomInfo").textContent = "";
  startCount(room, false);
  $("#camMsg").textContent = `${room}호로 넘어왔어요. 옷더미를 비춰 주세요.`;
}
$("#nextRoomBtn").addEventListener("click", () => jumpRoom($("#nextRoomBtn").dataset.room));
$("#nextRoomSel").addEventListener("change", () => { $("#pickRoomBtn").disabled = !$("#nextRoomSel").value; });
$("#pickRoomBtn").addEventListener("click", () => jumpRoom($("#nextRoomSel").value));
$("#swapStageBtn").addEventListener("click", () => {
  closeNext();
  document.querySelector(`[data-stage="${otherStage(SESS.stage)}"]`).click();
});
$("#closeNextBtn").addEventListener("click", closeNext);
$("#nextPanel").addEventListener("keydown", (e) => {
  if (e.target.tagName === "SELECT") return;
  const b = { 1: "#sameRoomBtn", 2: "#nextRoomBtn", 3: "#swapStageBtn", 4: "#editShotBtn" }[e.key];
  if (b && !$(b).disabled && !$(b).hidden) { e.preventDefault(); $(b).click(); }
});

async function loadSaved() {
  try {
    const r = await api("/api/captures");
    S.captured = r;
    const sum = (c) => Object.values(c).reduce((a, b) => a + b, 0);
    const line = (st) => {
      const rooms = Object.entries(r[st]);
      return `<div><span class="st">${stageKo(st)}</span>${rooms.length ? rooms.map(([x, c]) => `${x}호 ${sum(c)}벌`).join(", ") : '<span class="muted">없음</span>'}</div>`;
    };
    $("#savedList").innerHTML = line("IN") + line("OUT");
  } catch { /* 표시만 생략 */ }
}

// ---------------- 결과 ----------------
$("#cmpBtn").addEventListener("click", runCompare);
$("#showAll").addEventListener("change", runCompare);
$("#resDay").addEventListener("change", runCompare);

async function runCompare() {
  const day = $("#resDay").value, all = $("#showAll").checked;
  $("#resSummary").textContent = "비교 중이에요…";
  let r;
  try { r = await api(`/api/compare?day=${encodeURIComponent(day)}&all=${all}`); }
  catch (e) { $("#resSummary").textContent = e.message; return; }
  const res = r.result, L = r.labels;
  const sug = {}; res.suggestions.forEach((s) => { sug[s.item.uid] = s; });
  const flows = {}; res.count_flows.forEach((f) => { flows[f.found_in_room + f.cls] = f; });
  const reports = res.reports.filter((x) => all || !x.ok);
  const issues = res.reports.filter((x) => !x.ok).length;
  let sum = r.compared ? `입고·출고를 모두 찍은 호실 ${r.compared}개를 비교했어요. ` : "입고·출고를 모두 찍은 호실이 아직 없어요. ";
  if (r.compared) sum += issues ? `<span style="color:#b3261e;font-weight:600">확인이 필요한 호실 ${issues}개</span>` : "모두 이상 없어요.";
  const pend = [];
  if (r.pending.IN_only.length) pend.push(`입고만 찍힘: ${r.pending.IN_only.map((x) => x + "호").join(", ")}`);
  if (r.pending.OUT_only.length) pend.push(`출고만 찍힘: ${r.pending.OUT_only.map((x) => x + "호").join(", ")}`);
  if (pend.length) sum += `<div class="muted">비교 대기 (한쪽만 찍힌 호실은 비교에서 빼요) · ${pend.join(" · ")}</div>`;
  if (r.simple_mode) sum += ` <span class="badge warn">간이 비교 모드</span>`;
  $("#resSummary").innerHTML = sum;

  const head = `<tr><th>호실</th><th>상태</th>${S.classes.map((k) => `<th class="num">${S.ko[k]}<br><span class="muted">입→출</span></th>`).join("")}<th>빠짐</th><th>남음 · 주인 추정</th><th>사람 확인</th></tr>`;
  const statusKo = { ok: "이상 없음", issue: "확인 필요", no_out: "출고 없음", no_in: "입고 없음" };
  const body = reports.map((x) => {
    const cells = S.classes.map((k) => {
      const a = x.count_in[k] || 0, b = x.count_out[k] || 0;
      return `<td class="num${a !== b ? " need" : ""}">${a || b ? `${a}→${b}` : ""}</td>`;
    }).join("");
    const miss = [...x.missing.map((i) => esc(i.label)), ...Object.entries(x.missing_count_only).map(([k, n]) => `${S.ko[k]} ${n}개 (개수만 비교)`)];
    const extra = [...x.extra.map((i) => {
      const s = sug[i.uid];
      let t = esc(i.label);
      if (s && s.best_room) t += s.confidence === "high" ? ` → ${s.best_room}호 추정 (신뢰 높음, ${s.score.toFixed(2)})` : ` → <span class="lo">${s.best_room}호 추정 (신뢰 낮음, 확인 필요)</span>`;
      else if (s && s.candidates.length) t += ` → <span class="lo">후보 ${s.candidates.map(([rm, sc]) => `${rm}호(${sc.toFixed(2)})`).join(", ")} · 확인 필요</span>`;
      else t += ` → <span class="lo">주인을 찾지 못했어요</span>`;
      return t;
    }), ...Object.entries(x.extra_count_only).map(([k, n]) => {
      const f = flows[x.room + k];
      const tail = f && f.candidate_rooms.length ? ` → 후보 ${f.candidate_rooms.map((c) => c + "호").join(", ")}${f.confidence === "high" ? "" : " (확인 필요)"}` : "";
      return `${S.ko[k]} ${n}개${tail}`;
    })];
    const need = x.weak_matches.map(([a, b, s]) => `같은 옷인지 애매: ${esc(L[a] || a)} ↔ ${esc(L[b] || b)} (${s.toFixed(2)})`);
    if (x.status === "no_out") need.push("출고 사진이 없어요");
    if (x.status === "no_in") need.push("입고 기록이 없어요");
    const ul = (arr) => (arr.length ? `<ul>${arr.map((t) => `<li>${t}</li>`).join("")}</ul>` : "");
    return `<tr class="${x.ok ? "ok" : "issue"}"><td><b>${esc(x.room)}호</b></td><td class="st">${statusKo[x.status] || x.status}</td>${cells}<td>${ul(miss)}</td><td>${ul(extra)}</td><td class="need">${ul(need)}</td></tr>`;
  }).join("");
  $("#resTable").innerHTML = head + (body || `<tr><td colspan="${S.classes.length + 5}" class="muted">${!r.compared ? "비교할 호실이 없어요." : all ? "기록이 없어요." : "문제가 있는 호실이 없어요. 전체 보기를 켜면 모든 호실이 보여요."}</td></tr>`);
  $("#reportText").textContent = r.report;
}

// ---------------- 설정 ----------------
const NUM_KEYS = ["conf", "iou", "n_frames", "w_emb", "w_color", "match_thr", "suggest_thr", "weak_margin"];
function fillSettings() {
  if (S.status && !$("#wipeStart").value) { $("#wipeStart").value = S.status.today; $("#wipeEnd").value = S.status.today; }
  NUM_KEYS.forEach((k) => { $("#s-" + k).value = S.settings[k]; });
  $("#s-agnostic").checked = !!S.settings.agnostic;
  const st = S.status, d = st.det;
  const rows = [
    ["비교 방식", st.simple_mode ? `간이 비교 모드 (${st.simple_reason})` : "임베딩 + 색 비교"],
    ["호실 읽기", st.ocr ? "사용 가능" : `사용 불가 (${st.ocr_reason})`],
    ["탐지 모델 입력", `${d.input[0]}×${d.input[1]}`],
    ["탐지 모델 출력", `${JSON.stringify(d.output_shape)} · ${d.kind === "nms" ? "NMS 완료 형태" : "raw (직접 디코드 + NMS)"}`],
    ["찍는 구역(ROI)", st.roi.join(", ")],
  ];
  $("#sysInfo").innerHTML = rows.map(([a, b]) => `<dt>${a}</dt><dd>${esc(b)}</dd>`).join("");
}
// ---------------- 기록 지우기 ----------------
const WIPE = { body: null };
function wipeRangeUi() {
  const all = $("#wipeAll").checked;
  $("#wipeStart").disabled = all; $("#wipeEnd").disabled = all;
}
$("#wipeAll").addEventListener("change", wipeRangeUi);
async function askWipe(body, label) {
  const q = body.all ? "all=true" : `start=${body.start}&end=${body.end}`;
  try {
    const c = await api(`/api/records/count?${q}`);
    if (!c.captures) { $("#wipeConfirm").innerHTML = `<div class="notice info">${esc(label)}에 지울 기록이 없어요.</div>`; WIPE.body = null; return; }
    WIPE.body = body;
    const days = c.days.length > 3 ? `${c.days[0]} ~ ${c.days[c.days.length - 1]} 중 ${c.days.length}일` : c.days.join(", ");
    $("#wipeConfirm").innerHTML = `<div class="notice bad">${esc(label)} 기록을 지울까요? 날짜: ${esc(days)} · 입고 ${c.IN}건, 출고 ${c.OUT}건 (호실별 기록), 옷 ${c.items}벌. 되돌릴 수 없어요.
      <div class="bar"><button type="button" class="danger" id="wipeGo">지우기</button><button type="button" id="wipeCancel">취소</button></div></div>`;
    $("#wipeGo").addEventListener("click", doWipe);
    $("#wipeCancel").addEventListener("click", () => { $("#wipeConfirm").innerHTML = ""; WIPE.body = null; });
  } catch (e) { $("#wipeConfirm").innerHTML = `<div class="notice bad">${esc(e.message)}</div>`; }
}
async function doWipe() {
  if (!WIPE.body) return;
  $("#wipeGo").disabled = true;
  try {
    const r = await api("/api/records/delete", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(WIPE.body) });
    WIPE.body = null;
    $("#wipeConfirm").innerHTML = `<div class="notice info">기록 ${r.deleted}건을 지웠어요.</div>`;
    LAST.data = null; closeNext(); $("#review").hidden = true;
    if (SESS.step === "count" && SESS.room) startCount(SESS.room, false);
    loadSaved();
  } catch (e) { $("#wipeConfirm").innerHTML = `<div class="notice bad">${esc(e.message)}</div>`; }
}
$("#wipeTodayBtn").addEventListener("click", () => { const d = S.status.today; askWipe({ start: d, end: d }, `오늘(${d})`); });
$("#wipeRangeBtn").addEventListener("click", () => {
  if ($("#wipeAll").checked) return askWipe({ all: true }, "전체 기간");
  const a = $("#wipeStart").value, b = $("#wipeEnd").value;
  if (!a || !b) { $("#wipeConfirm").innerHTML = `<div class="notice">시작 날짜와 끝 날짜를 골라 주세요. 전체를 지우려면 '전체 기간'을 켜세요.</div>`; return; }
  const [x, y] = a <= b ? [a, b] : [b, a];
  askWipe({ start: x, end: y }, `${x} ~ ${y}`);
});

$("#setForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const body = { agnostic: $("#s-agnostic").checked };
  NUM_KEYS.forEach((k) => { body[k] = Number($("#s-" + k).value); });
  try {
    S.settings = await api("/api/settings", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    fillSettings(); $("#setMsg").textContent = "설정을 저장했어요.";
  } catch (er) { $("#setMsg").textContent = er.message; }
});
$("#resetBtn").addEventListener("click", async () => {
  S.settings = await api("/api/settings/reset", { method: "POST" });
  fillSettings(); $("#setMsg").textContent = "시작값으로 되돌렸어요.";
});

init().catch((e) => {
  $("#camMsg").textContent = "앱을 불러오지 못해 카메라를 켤 수 없어요. 새로고침해 주세요."; document.querySelector("main").insertAdjacentHTML("afterbegin", `<div class="notice bad">앱을 불러오지 못했어요: ${esc(e.message)}</div>`); });
window.addEventListener("resize", () => drawReview());
