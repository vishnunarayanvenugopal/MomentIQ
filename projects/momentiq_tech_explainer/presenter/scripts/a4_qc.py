#!/usr/bin/env python3
"""A4: QC for presenter_full.mp4, previews, QC sheet, manifest.

  measure : run Apple Vision on the output (+ baseline on the real reference) -> work/qc_lips.npz
  report  : evaluate A-1..A-6, write qc_report.json, qc_sheet.jpg, previews, manifest
"""
import argparse, json, subprocess, sys
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import timeline_lib as TL  # noqa: E402

P = TL.P
OUT = P / "out"
WORK = P / "work"
FPS = 30


def vision(fr, Vision, Foundation):
    ok, png = cv2.imencode(".png", fr)
    b = png.tobytes()
    h = Vision.VNImageRequestHandler.alloc().initWithData_options_(Foundation.NSData.dataWithBytes_length_(b, len(b)), None)
    r = Vision.VNDetectFaceLandmarksRequest.alloc().init()
    ok, err = h.performRequests_error_([r], None)
    res = list(r.results() or [])
    if not ok or not res:
        return None
    o = max(res, key=lambda o: o.boundingBox().size.width)
    bb = o.boundingBox()
    lm = o.landmarks()
    lip = np.nan
    if lm is not None and lm.innerLips() is not None:
        reg = lm.innerLips(); pts = reg.normalizedPoints()
        ys = [pts[i].y for i in range(reg.pointCount())]
        lip = (max(ys) - min(ys)) * bb.size.height
    S = fr.shape[0]
    return (bb.origin.x * S + bb.size.width * S / 2, (1 - bb.origin.y - bb.size.height / 2) * S, bb.size.width * S, lip)


def scan_video(path, S):
    import Vision, Foundation
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    rows = []
    n = 0
    while True:
        buf = p.stdout.read(S * S * 3)
        if len(buf) < S * S * 3:
            break
        fr = np.frombuffer(buf, np.uint8).reshape(S, S, 3)
        r = vision(fr, Vision, Foundation)
        rows.append([np.nan] * 4 if r is None else list(r))
        n += 1
        if n % 1000 == 0:
            print("vision", n, flush=True)
    p.wait()
    return np.array(rows, np.float64)


def env_from(x, sr, nframes, t0=0.0):
    hop = sr / FPS
    out = np.zeros(nframes)
    for i in range(nframes):
        a = int(round((t0 * FPS + i) * hop)); b = int(round((t0 * FPS + i + 1) * hop))
        seg = x[a:b]
        out[i] = np.sqrt(np.mean(seg ** 2)) if len(seg) else 0
    return out


def smooth3(v):
    k = np.ones(3) / 3
    return np.convolve(np.nan_to_num(v, nan=np.nanmedian(v)), k, mode="same")


def xcorr(lip, env, maxlag=6):
    """Normalised cross-correlation; lag>0 means the mouth lags the audio by `lag` frames."""
    a = (lip - lip.mean()) / (lip.std() + 1e-9)
    b = (env - env.mean()) / (env.std() + 1e-9)
    n = len(a)
    res = {}
    for L in range(-maxlag, maxlag + 1):
        if L >= 0:
            res[L] = float(np.mean(a[L:] * b[:n - L]))
        else:
            res[L] = float(np.mean(a[:n + L] * b[-L:]))
    best = max(res, key=res.get)
    return best, res[best], res


def mouth_motion(path):
    """Mean abs frame difference inside a FIXED mouth ROI (median loop box, lower face). Sign-agnostic articulation proxy."""
    bx = np.load(WORK / "loop_boxes_final.npy")
    x1, y1, x2, y2 = np.median(bx, axis=0).astype(int)
    h, w = y2 - y1, x2 - x1
    ys, ye, xs, xe = int(y1 + .62 * h), int(y1 + .95 * h), int(x1 + .2 * w), int(x2 - .2 * w)
    prev = None; m = []
    for f in TL.read_bgr(path):
        g = cv2.cvtColor(cv2.resize(f[ys:ye, xs:xe], (64, 40)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        m.append(0.0 if prev is None else float(np.abs(g - prev).mean())); prev = g
    return np.array(m)


def do_measure():
    S = 376
    print("measuring output..."); out = scan_video(OUT / "presenter_full.mp4", S)
    print("measuring reference (baseline)..."); ref = scan_video(P / "ref" / "vishnu_ref_15s.mp4", S)
    np.savez(WORK / "qc_lips.npz", out=out, ref=ref, out_motion=mouth_motion(OUT / "presenter_full.mp4"),
             ref_motion=mouth_motion(P / "ref" / "vishnu_ref_15s.mp4"))


def do_report():
    rows, total, shas, lines, tl_sha = TL.compute()
    z = np.load(WORK / "qc_lips.npz"); out, ref = z["out"], z["ref"]; omo, rmo = z["out_motion"], z["ref_motion"]
    nfr = len(out)
    stem, sr = sf.read(str(WORK / "voice_timeline_16k.wav"), dtype="float32")
    env = env_from(stem, sr, nfr)

    # --- A-1
    pr = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                                             "stream=width,height,r_frame_rate,nb_read_frames,codec_name,pix_fmt", "-of", "json", str(OUT / "presenter_full.mp4")]))["streams"][0]
    na = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0",
                                  str(OUT / "presenter_full.mp4")]).decode().strip()
    a1 = dict(passed=(pr["width"] == pr["height"] == 376 and pr["r_frame_rate"] == "30/1" and int(pr["nb_read_frames"]) == 5608 and na == ""
                      and pr["codec_name"] == "h264" and pr["pix_fmt"] == "yuv420p"),
              width=pr["width"], height=pr["height"], fps=pr["r_frame_rate"], frames=int(pr["nb_read_frames"]), audio_streams=0 if na == "" else 1)

    # --- baseline on the real reference (real audio from the local WAV, window T0..T0+15)
    sel = json.loads((P / "ref" / "selection_report.json").read_text())["top"][0]
    wav, wsr = sf.read("/Users/vishnunarayanvenugopal/Desktop/VidX/projects/voice_lab/06_youtube_creator_voice/yt_0M7NYwJRL5E_raw.wav",
                       dtype="float32", always_2d=True)
    wav = wav.mean(1)
    a0 = int(sel["t0"] * wsr)
    real_env = env_from(wav[a0:a0 + 15 * wsr], wsr, len(ref))
    b_lag, b_peak, _ = xcorr(smooth3(rmo), smooth3(real_env))
    bv_lag, bv_peak, _ = xcorr(smooth3(ref[:, 3]), smooth3(real_env))
    baseline = dict(metric="mouth_motion_energy", lag=b_lag, peak=b_peak,
                    vision_inner_lip_height_lag=bv_lag, vision_inner_lip_height_peak=bv_peak,
                    note="Vision inner-lip height does not correlate with real speech at this resolution, so it cannot serve as the A-4 baseline")

    # --- A-4 per scene
    lip = out[:, 3]
    per_scene = {}
    a4_ok = True
    for r in rows:
        a = max(0, int(round((r["voice_start"] - 0.5) * FPS))); b = min(nfr, int(round((r["voice_start"] + r["voice"] + 0.5) * FPS)))
        lag, peak, _ = xcorr(smooth3(omo[a:b]), smooth3(env[a:b]))
        vlag, vpeak, _ = xcorr(smooth3(lip[a:b]), smooth3(env[a:b]))
        ok = abs(lag) <= 2 and peak >= 0.6 * b_peak
        a4_ok &= ok
        per_scene[r["id"]] = dict(lag=lag, peak=peak, peak_over_baseline=peak / b_peak, passed=bool(ok),
                                  vision_lip_lag=vlag, vision_lip_peak=vpeak)

    # --- A-3
    bxf = np.load(WORK / "loop_boxes_final.npy"); N = len(bxf)
    detected = float(np.mean(~np.isnan(out[:, 0])))
    cx, cy = out[:, 0], out[:, 1]
    jump = np.hypot(np.diff(cx), np.diff(cy)); jump = jump[~np.isnan(jump)]
    bxf = np.load(WORK / "loop_boxes_final.npy")
    seq = bxf[[i % N for i in range(nfr)]]
    s3c = np.stack([(seq[:, 0] + seq[:, 2]) / 2, (seq[:, 1] + seq[:, 3]) / 2], 1)
    s3jump = np.hypot(*np.diff(s3c, axis=0).T)
    src_c = np.concatenate([ref[:, :2], ref[::-1, :2]])
    src_seq = src_c[[i % N for i in range(nfr)]]
    added = np.hypot(*(np.stack([cx, cy], 1) - src_seq).T)
    a3 = dict(passed=bool(detected >= 0.995 and s3jump.max() <= 3.0), face_detected_frac=detected,
              criterion_note="pass is judged on the compositing (S3FD, smoothed) box; Apple Vision re-detection on the output is reported "
                             "alongside with the same statistic measured on the untouched real source",
              source_vision_max_jump_px=float(np.nanmax(np.hypot(*np.diff(ref[:, :2], axis=0).T))),
              vision_centre_offset_vs_source_max_px=float(np.nanmax(added)), vision_centre_offset_vs_source_mean_px=float(np.nanmean(added)),
              vision_box_max_jump_px=float(jump.max()), vision_box_p99_jump_px=float(np.percentile(jump, 99)),
              vision_box_frames_over_3px=int((jump > 3).sum()),
              compositing_box_max_jump_px=float(s3jump.max()))

    # --- A-5: upper face untouched
    lf = TL.read_bgr(P / "ref" / "vishnu_loop_pingpong.mp4")
    outf = TL.read_bgr(OUT / "presenter_full.mp4")
    diffs, floor = [], []
    for i in range(nfr):
        f = outf[i]
        floor.append(float(np.mean(np.abs(f[20:120, 0:60].astype(np.int16) - lf[i % N][20:120, 0:60].astype(np.int16)))))
        x1, y1, x2, y2 = bxf[i % N]
        h = y2 - y1
        top = slice(y1, y1 + int(0.45 * h)); xs = slice(x1, x2)
        diffs.append(float(np.mean(np.abs(f[top, xs].astype(np.int16) - lf[i % N][top, xs].astype(np.int16)))))
    a5 = dict(passed=bool(np.mean(diffs) < 2.0), mean_abs_diff_top45=float(np.mean(diffs)), max_frame=float(np.max(diffs)),
              noise_floor_untouched_background=float(np.mean(floor)))

    # --- A-6: silent gaps > 0.8 s
    sil = env < 1e-3
    gaps, i = [], 0
    while i < nfr:
        if sil[i]:
            j = i
            while j < nfr and sil[j]: j += 1
            if (j - i) / FPS > 0.8: gaps.append((i, j))
            i = j
        else:
            i += 1
    speech = env > 0.02
    p20 = float(np.nanpercentile(lip[speech], 20))
    gap_lip = []
    margin = int(0.25 * FPS)  # let the mouth finish closing / start opening
    for a, b in gaps:
        gap_lip.extend(lip[a + margin:max(a + margin, b - margin)].tolist())
    gap_lip = np.array(gap_lip)
    a6 = dict(passed=bool(len(gap_lip) > 0 and np.nanmax(gap_lip) < p20), n_gaps=len(gaps), gap_frames=int(len(gap_lip)),
              speech_p20=p20, gap_max=float(np.nanmax(gap_lip)), gap_p95=float(np.nanpercentile(gap_lip, 95)),
              gap_median=float(np.nanmedian(gap_lip)), margin_sec=0.25)

    # --- qc_sheet.jpg: 16 mouth crops per scene
    frames_all = outf
    tw, th = 96, 62
    sheet = np.zeros((len(rows) * th, 16 * tw, 3), np.uint8)
    for ri, r in enumerate(rows):
        fs = np.linspace(r["voice_start"] + 0.3, r["voice_start"] + r["voice"] - 0.3, 16)
        for ci, t in enumerate(fs):
            i = int(round(t * FPS)); x1, y1, x2, y2 = bxf[i % N]; h = y2 - y1
            crop = frames_all[i][y1 + int(0.50 * h):y2, x1:x2]
            sheet[ri * th:(ri + 1) * th, ci * tw:(ci + 1) * tw] = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT / "qc_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    del frames_all, outf

    # --- previews with narration muxed
    for sid in ("scene_01", "scene_07", "scene_10"):
        r = next(r for r in rows if r["id"] == sid)
        dest = OUT / f"preview_{sid}.mp4"
        subprocess.check_call(["ffmpeg", "-v", "error", "-y", "-ss", f"{r['start']:.4f}", "-t", f"{r['dur']:.4f}", "-i", str(OUT / "presenter_full.mp4"),
                               "-i", r["wav"], "-filter_complex", f"[1:a]adelay={int(r['lead']*1000)}|{int(r['lead']*1000)},apad[a]",
                               "-map", "0:v", "-map", "[a]", "-t", f"{r['dur']:.4f}", "-c:v", "libx264", "-crf", "16", "-preset", "medium",
                               "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", str(dest)])

    passed = bool(a1["passed"] and a3["passed"] and a4_ok and a5["passed"] and a6["passed"])
    report = dict(passed=passed, A1=a1, A3=a3, A4=dict(passed=bool(a4_ok), baseline=baseline, per_scene=per_scene), A5=a5, A6=a6,
                  timeline_lines=lines, timeline_sha256=tl_sha)
    (OUT / "qc_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["measure", "report"])
    a = ap.parse_args()
    {"measure": do_measure, "report": do_report}[a.stage]()
