"""조각 zip(또는 풀린 .bin)을 합쳐 models/ 아래에 원본 파일을 복원한다."""
import hashlib, zipfile
from pathlib import Path

MANIFEST = {
 "files": [
  {
   "target": "models/clothes_det.onnx",
   "parts": [
    "clothes_det_onnx_p000.bin",
    "clothes_det_onnx_p001.bin",
    "clothes_det_onnx_p002.bin"
   ],
   "sha256": "87148b90eb33c269aff6b2d321308b0b5bee1a97e968aa0798eaf1e2ed3f44d6",
   "size": 37937444
  },
  {
   "target": "models/dinov2_embed.onnx",
   "parts": [
    "dinov2_embed_onnx_p000.bin",
    "dinov2_embed_onnx_p001.bin",
    "dinov2_embed_onnx_p002.bin",
    "dinov2_embed_onnx_p003.bin",
    "dinov2_embed_onnx_p004.bin"
   ],
   "sha256": "4d79f26590fe63119a3eb7cd82c73ca86b35e1b04cb0d01fc335c44b9c1ecf05",
   "size": 88393377
  },
  {
   "target": "models/classes.json",
   "parts": [
    "classes_json_p000.bin"
   ],
   "sha256": "cd054ee21d42b3d40effad01ed92bb410ce55fa6451d7010e617646977565cb2",
   "size": 65
  },
  {
   "target": "models/match_calibration.json",
   "parts": [
    "match_calibration_json_p000.bin"
   ],
   "sha256": "864cc1399fb3291db266ce1e6b4da140049c30fd890ee484098356c13f007544",
   "size": 159
  },
  {
   "target": "models/room_det.onnx",
   "parts": [
    "room_det_onnx_p000.bin"
   ],
   "sha256": "d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9",
   "size": 4745517
  },
  {
   "target": "models/room_rec.onnx",
   "parts": [
    "room_rec_onnx_p000.bin"
   ],
   "sha256": "48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b",
   "size": 10857958
  }
 ]
}

def _read_part(src, part):
    p = src / part
    if p.exists():
        return p.read_bytes()
    found = next(src.rglob(part), None)          # zip이 풀려서 하위 폴더에 있을 때
    if found:
        return found.read_bytes()
    zname = Path(part).stem + ".zip"
    z = src / zname
    if not z.exists():
        z = next(src.rglob(zname), None)
    if z:
        with zipfile.ZipFile(z) as zf:
            return zf.read(part)
    raise FileNotFoundError("조각을 찾을 수 없습니다: " + part)

def assemble(src_dir=None, dst_dir=None):
    src = Path(src_dir or Path(__file__).parent)
    dst = Path(dst_dir or src)
    for f in MANIFEST["files"]:
        out = dst / f["target"]
        if out.exists() and out.stat().st_size == f["size"]:
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256()
        with open(out, "wb") as w:
            for part in f["parts"]:
                data = _read_part(src, part)
                h.update(data)
                w.write(data)
        if h.hexdigest() != f["sha256"]:
            out.unlink()
            raise RuntimeError("파일이 손상됐습니다: " + f["target"])
    return dst

if __name__ == "__main__":
    print("복원 완료:", assemble())
