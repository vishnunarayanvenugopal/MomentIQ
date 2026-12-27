#!/usr/bin/env python3
"""A2: locate the webcam inset circle, scan faces with Apple Vision, rank 15 s windows.

Stages (run in order, each caches to ../work):
  circle  -> work/circle.json
  scan    -> work/scan.npz        (5 fps Vision landmarks / quality / ring frames)
  select  -> ref/selection_report.json (+ prints winner)
"""
import argparse, json, subprocess, sys
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf

P = Path(__file__).resolve().parents[1]
SRC = P / "source" / "yt_0M7NYwJRL5E_299.mp4"
WAV = Path("/Users/vishnunarayanvenugopal/Desktop/VidX/projects/voice_lab/06_youtube_creator_voice/yt_0M7NYwJRL5E_raw.wav")
WORK = P / "work"
EXPECT = (1428, 236, 186)


def run_circle():
    d = WORK / "probe30"
    d.mkdir(parents=True, exist_ok=True)
    dur = float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(SRC)]))
    frames = []
    for i in range(30):
        t = 15 + (dur - 30) * i / 29
        out = d / f"f{i:02d}.png"
        subprocess.check_call(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", str(SRC),
                               "-frames:v", "1", str(out)])
        frames.append(cv2.imread(str(out)))
    med = np.median(np.stack(frames), axis=0).astype(np.uint8)
    gray = cv2.cvtColor(med, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.5)
    # restrict search to the top-right region
    mask = np.zeros_like(gray)
    mask[0:480, 1100:] = 255
    g = cv2.bitwise_and(gray, mask)
    cs = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1, minDist=50, param1=100, param2=30,
                          minRadius=150, maxRadius=220)
    cv2.imwrite(str(WORK / "median_frame.png"), med)
    if cs is None:
        sys.exit("STOP: no circle found")
    cands = sorted(cs[0], key=lambda c: abs(c[0] - EXPECT[0]) + abs(c[1] - EXPECT[1]))
    print("candidates:", [tuple(round(float(v), 1) for v in c) for c in cands[:5]])
    cx, cy, r = [float(v) for v in cands[0]]
    if abs(cx - EXPECT[0]) > 25 or abs(cy - EXPECT[1]) > 25:
        sys.exit(f"STOP: best circle ({cx},{cy},{r}) is >25px from expected {EXPECT}")
    # refine radius: pick the radius maximising mean edge strength on the ring
    gx = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    best = None
    for dx in range(-4, 5):
        for dy in range(-4, 5):
            for rr in np.arange(r - 6, r + 6.5, 1.0):
                th = np.linspace(0, 2 * np.pi, 720, endpoint=False)
                xs = np.clip((cx + dx + rr * np.cos(th)).round().astype(int), 0, mag.shape[1] - 1)
                ys = np.clip((cy + dy + rr * np.sin(th)).round().astype(int), 0, mag.shape[0] - 1)
                s = mag[ys, xs].mean()
                if best is None or s > best[0]:
                    best = (s, cx + dx, cy + dy, rr)
    _, cx, cy, r = best
    S = int(np.ceil(2 * r)) + 2
    S += S % 2
    X0 = int(round(cx - S / 2))
    Y0 = int(round(cy - S / 2))
    out = dict(cx=cx, cy=cy, r=r, S=S, X0=X0, Y0=Y0)
    (WORK / "circle.json").write_text(json.dumps(out, indent=1))
    print("circle:", out)
    vis = med.copy()
    cv2.circle(vis, (int(cx), int(cy)), int(r), (0, 255, 0), 2)
    cv2.rectangle(vis, (X0, Y0), (X0 + S, Y0 + S), (0, 0, 255), 2)
    cv2.imwrite(str(WORK / "circle_check.jpg"), vis[0:520, 1100:])


def vision_face(png_bytes, objc):
    import Vision, Foundation
    data = Foundation.NSData.dataWithBytes_length_(png_bytes, len(png_bytes))
    h = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
    r1 = Vision.VNDetectFaceLandmarksRequest.alloc().init()
    r2 = Vision.VNDetectFaceCaptureQualityRequest.alloc().init()
    ok, err = h.performRequests_error_([r1, r2], None)
    if not ok:
        return None
    obs = list(r1.results() or [])
    q = list(r2.results() or [])
    if not obs:
        return None
    o = max(obs, key=lambda o: o.boundingBox().size.width)
    bb = o.boundingBox()
    box = (bb.origin.x, bb.origin.y, bb.size.width, bb.size.height)  # normalised, bottom-left origin
    roll = float(o.roll()) if o.roll() is not None else np.nan
    yaw = float(o.yaw()) if o.yaw() is not None else np.nan
    quality = np.nan
    if q:
        oq = max(q, key=lambda o: o.boundingBox().size.width)
        if oq.faceCaptureQuality() is not None:
            quality = float(oq.faceCaptureQuality())
    lip = np.nan
    lm = o.landmarks()
    if lm is not None and lm.innerLips() is not None:
        reg = lm.innerLips()
        pts = reg.normalizedPoints()
        ys = [pts[i].y for i in range(reg.pointCount())]
        lip = (max(ys) - min(ys)) * bb.size.height  # fraction of crop height
    return box, roll, yaw, quality, lip


def run_scan():
    c = json.loads((WORK / "circle.json").read_text())
    S, X0, Y0 = c["S"], c["X0"], c["Y0"]
    dur = float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(SRC)]))
    n_exp = int(dur * 5)
    cmd = ["ffmpeg", "-v", "error", "-i", str(SRC), "-an",
           "-vf", f"crop={S}:{S}:{X0}:{Y0},fps=5", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    fsz = S * S * 3
    boxes, rolls, yaws, quals, lips, small = [], [], [], [], [], []
    i = 0
    while True:
        buf = proc.stdout.read(fsz)
        if len(buf) < fsz:
            break
        fr = np.frombuffer(buf, np.uint8).reshape(S, S, 3)
        ok, png = cv2.imencode(".png", fr)
        res = vision_face(png.tobytes(), None)
        if res is None:
            boxes.append([np.nan] * 4); rolls.append(np.nan); yaws.append(np.nan)
            quals.append(np.nan); lips.append(np.nan)
        else:
            b, ro, ya, qu, li = res
            boxes.append(b); rolls.append(ro); yaws.append(ya); quals.append(qu); lips.append(li)
        small.append(cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (94, 94), interpolation=cv2.INTER_AREA))
        i += 1
        if i % 500 == 0:
            print(f"scan {i}/{n_exp}", flush=True)
    proc.wait()
    np.savez(WORK / "scan.npz", boxes=np.array(boxes, np.float32), roll=np.array(rolls, np.float32),
             yaw=np.array(yaws, np.float32), quality=np.array(quals, np.float32),
             lip=np.array(lips, np.float32), small=np.array(small, np.uint8), S=S)
    print("scan done frames:", i)


def run_select():
    c = json.loads((WORK / "circle.json").read_text())
    S = c["S"]
    z = np.load(WORK / "scan.npz")
    boxes, roll, yaw, q, small = z["boxes"], z["roll"], z["yaw"], z["quality"], z["small"]
    n = len(boxes)
    fps = 5
    # box in crop px; Vision y origin is bottom-left -> flip
    bw = boxes[:, 2] * S
    bh = boxes[:, 3] * S
    bx = boxes[:, 0] * S
    by = (1 - boxes[:, 1] - boxes[:, 3]) * S
    cxs = bx + bw / 2
    cys = by + bh / 2
    found = ~np.isnan(bw)

    # speech RMS per second from the local WAV
    w, sr = sf.read(str(WAV), dtype="float32", always_2d=True)
    w = w.mean(1)
    secs = int(len(w) / sr)
    rms = np.array([np.sqrt(np.mean(w[s * sr:(s + 1) * sr] ** 2)) for s in range(secs)])
    rms_n = rms / (np.percentile(rms, 95) + 1e-9)

    # ring region: inside circle (r-6), outside face box (padded 10%)
    SM = 94
    k = SM / S
    yy, xx = np.mgrid[0:SM, 0:SM]
    inside = (xx - SM / 2) ** 2 + (yy - SM / 2) ** 2 < ((c["r"] - 6) * k) ** 2
    med_box = np.nanmedian(np.stack([bx, by, bw, bh], 1), axis=0)
    pad = 0.10
    x0 = (med_box[0] - pad * med_box[2]) * k
    x1 = (med_box[0] + med_box[2] * (1 + pad)) * k
    y0 = (med_box[1] - pad * med_box[3]) * k
    y1 = (med_box[1] + med_box[3] * (1 + pad)) * k
    ring = inside & ~((xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1))

    def ring_stat(a, b):
        blk = small[a:b].astype(np.float32)
        med = np.median(blk, axis=0)
        d = np.abs(blk - med)[:, ring].mean(1)
        return float(np.percentile(d, 95))

    W = 15 * fps
    stride = fps
    # calibrate: first 60 s
    cal = [ring_stat(a, a + W) for a in range(0, 60 * fps - W + 1, stride)]
    thr = 1.5 * float(np.median(cal))
    print(f"ring threshold {thr:.2f} (cal median {np.median(cal):.2f}, max {np.max(cal):.2f})")

    cands = []
    for a in range(0, n - W + 1, stride):
        b = a + W
        if not found[a:b].all():
            continue
        if np.nanmin(bw[a:b]) < 150:
            continue
        if abs(np.nanmedian(roll[a:b])) > 0.15 or abs(np.nanmedian(yaw[a:b])) > 0.15:
            continue
        if np.nanstd(cxs[a:b]) > 6 or np.nanstd(cys[a:b]) > 6:
            continue
        rs = ring_stat(a, b)
        if rs > thr:
            continue
        t0 = a / fps
        rm = float(np.mean(rms_n[int(t0):int(t0) + 15]))
        mq = float(np.nanmean(q[a:b]))
        score = mq - 0.15 * rm
        cands.append(dict(t0=t0, t1=t0 + 15, score=score, quality=mq, speech_rms_norm=rm,
                          min_face_w=float(np.nanmin(bw[a:b])), cx_std=float(np.nanstd(cxs[a:b])),
                          cy_std=float(np.nanstd(cys[a:b])), ring=rs,
                          roll=float(np.nanmedian(roll[a:b])), yaw=float(np.nanmedian(yaw[a:b]))))
    cands.sort(key=lambda d: -d["score"])
    # top 3 non-overlapping
    top = []
    for cd in cands:
        if all(abs(cd["t0"] - t["t0"]) >= 15 for t in top):
            top.append(cd)
        if len(top) == 3:
            break
    rep = dict(circle=c, ring_threshold=thr, n_candidates=len(cands),
               face_found_frac=float(found.mean()), top=top)
    (P / "ref" / "selection_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["circle", "scan", "select"])
    a = ap.parse_args()
    {"circle": run_circle, "scan": run_scan, "select": run_select}[a.stage]()
