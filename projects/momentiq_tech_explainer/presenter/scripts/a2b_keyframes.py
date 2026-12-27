#!/usr/bin/env python3
"""A2 step 7: 8 keyframes (high capture quality, eyes open, lips nearly closed, >=2 s apart)."""
import json, subprocess, shutil
from pathlib import Path
import cv2, numpy as np
import Vision, Foundation

P = Path(__file__).resolve().parents[1]
SRC = P / "source" / "yt_0M7NYwJRL5E_299.mp4"
c = json.loads((P / "work" / "circle.json").read_text())
S, X0, Y0 = c["S"], c["X0"], c["Y0"]
z = np.load(P / "work" / "scan.npz")
q, lip = z["quality"], z["lip"]
ok = ~np.isnan(q) & ~np.isnan(lip)
lip_thr = np.nanpercentile(lip[ok], 30)
idx = np.where(ok & (lip <= lip_thr))[0]
idx = idx[np.argsort(-q[idx])][:80]

def grab(t):
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(SRC), "-frames:v", "1",
        "-vf", f"crop={S}:{S}:{X0}:{Y0}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"])
    return np.frombuffer(raw, np.uint8).reshape(S, S, 3).copy()

def ear(fr):
    okk, png = cv2.imencode(".png", fr); b = png.tobytes()
    h = Vision.VNImageRequestHandler.alloc().initWithData_options_(Foundation.NSData.dataWithBytes_length_(b, len(b)), None)
    r = Vision.VNDetectFaceLandmarksRequest.alloc().init()
    h.performRequests_error_([r], None)
    if not r.results(): return None
    lm = r.results()[0].landmarks()
    vals = []
    for reg in (lm.leftEye(), lm.rightEye()):
        p = reg.normalizedPoints(); pts = np.array([[p[i].x, p[i].y] for i in range(reg.pointCount())])
        vals.append((pts[:, 1].max() - pts[:, 1].min()) / max(1e-6, pts[:, 0].max() - pts[:, 0].min()))
    return float(np.mean(vals))

cands = []
for i in idx:
    t = i / 5.0
    fr = grab(t)
    e = ear(fr)
    if e is not None:
        cands.append(dict(t=t, q=float(q[i]), lip=float(lip[i]), ear=e, fr=fr))
med_ear = np.median([c_["ear"] for c_ in cands])
cands = [c_ for c_ in cands if c_["ear"] >= med_ear]
cands.sort(key=lambda d: -d["q"])
chosen = []
for c_ in cands:
    if all(abs(c_["t"] - d["t"]) >= 2.0 for d in chosen):
        chosen.append(c_)
    if len(chosen) == 8: break
chosen.sort(key=lambda d: d["t"])
kd = P / "ref" / "keyframes"
for f in kd.glob("*.png"): f.unlink()
meta = []
for n, d in enumerate(chosen):
    name = f"kf{n+1:02d}_t{d['t']:.1f}"
    cv2.imwrite(str(kd / f"{name}_native.png"), d["fr"])
    cv2.imwrite(str(kd / f"{name}_2x.png"), cv2.resize(d["fr"], None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4))
    meta.append({k: d[k] for k in ("t", "q", "lip", "ear")} | {"file": name})
best = max(chosen, key=lambda d: d["q"])
# poster: 2x Lanczos, circle-masked-ready square (Track C applies the circle mask)
cv2.imwrite(str(P / "out" / "poster.png"), cv2.resize(best["fr"], None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4))
(kd / "keyframes.json").write_text(json.dumps(meta, indent=1))
print(len(chosen), "keyframes; poster from t=%.1f q=%.3f" % (best["t"], best["q"]))
for m in meta: print(m)
