"""Build the 13 real-footage reels (R01 .. R10). Pillow overlays on ffmpeg-decoded real frames; no drawtext.

Read-only sources: samples_drive/*.lrv, projects/full_bike_trip_film/{01_*,03_intel,04_plan,07_verify,06_render}, assets/luts,
configs/story_v090_full_6ch_film.yaml. Writes only inside inserts/.
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from diagram_kit import (AMBER, BG, CORAL, CYAN, DIM, MINT, VIOLET, WHITE, H, S, W, background, draw_text, ease, mix, pill, px, rgba, text_w,
                         FrameWriter)
from manifest_util import FILM, OUT, REPO, TABLE, WORK, X, prov, register
from real_kit import (GROUNDING, LUTS, PLAN_JSON, ff_frames, finish, fit_16x9, grade_chains, grounding_beat, new_overlay, plan, run_imu_cmd,
                      scrim, seg_chain, seg_info, seg_source, wrap_text, write_clip)

LRV = REPO / "samples_drive/LRV_20251221_065700_01_019.lrv"
FPS = 30
V360_IN = "dfisheye:ih_fov=193:iv_fov=193"  # reframe.py


def nframes(id_):
    return int(round(TABLE[id_][2] * FPS))


def seg_window(seg_id, start_off=0.0, dur=None):
    """(path, in_sec, out_sec) in the source file for a plan segment, optionally trimmed."""
    _, c = seg_info(seg_id)
    a = c["in_sec"] + start_off
    b = c["out_sec"] if dur is None else min(c["out_sec"], a + dur)
    return seg_source(seg_id), a, b


# --------------------------------------------------------------------------------------------------------------
def r01_ride_montage():
    id_ = "R01_ride_montage"
    F1 = FILM / "01_flat_streams"
    ST = FILM / "01_stabilized_5min"
    shots = [
        (ST / "trip_20251221_019_sub01_front_pov_16x9_stab.mp4", 2.0),
        (F1 / "trip_20251222_085_front_pov_16x9.mp4", 1.5),
        (F1 / "trip_20251225_179_front_pov_16x9.mp4", 2.0),
        (F1 / "trip_20251225_181_rear_selfie_16x9.mp4", 2.5),
        (ST / "trip_20251225_182_rear_selfie_16x9_stab.mp4", 1.0),
        (F1 / "trip_20251223_113_sub00_rear_selfie_16x9.mp4", 4.0),
    ]
    each = 1.05
    inputs, parts = [], []
    for i, (p, ss) in enumerate(shots):
        inputs += ["-ss", f"{ss}", "-t", f"{each}", "-i", str(p)]
        parts.append(f"[{i}:v]{fit_16x9()},format=yuv420p[s{i}]")
    fc = ";".join(parts) + ";" + "".join(f"[s{i}]" for i in range(6)) + "concat=n=6:v=1:a=0[v]"
    n = nframes(id_)

    def frames():
        for k, fr in enumerate(ff_frames(inputs, fc)):
            shot = min(5, int(k / (each * FPS)))
            ov, d = new_overlay()
            pill(d, 32, 650, f"SHOT {shot + 1} / 6", 26, WHITE, "Semibold", mono=False, fill_a=60, alpha=230)
            yield finish(fr, ov)

    write_clip(OUT / f"{id_}.mp4", frames(), n)
    return [prov(p, ss, ss + each) for p, ss in shots]


def _lrv_base(ss, dur, labels=True):
    inputs = ["-ss", f"{ss}", "-t", f"{dur}", "-i", str(LRV)]
    vf = "scale=1280:640:flags=lanczos,pad=1280:720:0:40:color=0x05070D,fps=30"
    return ff_frames(inputs, vf=vf)


def r02_raw_dual_fisheye():
    id_ = "R02_raw_dual_fisheye"
    n = nframes(id_)

    def frames():
        for k, fr in enumerate(_lrv_base(10, 6.3)):
            t = k / FPS
            a = ease((t - 0.5) / 0.5)
            ov, d = new_overlay()
            for cx, txt, col in ((320, "REAR LENS · the rider", AMBER), (960, "FRONT LENS · the road", CYAN)):
                tw = text_w(txt, 28, "Semibold")
                d.rounded_rectangle((px(cx - tw / 2 - 16), px(676), px(cx + tw / 2 + 16), px(716)), radius=px(20), fill=(5, 7, 13, int(200 * a)),
                                    outline=rgba(col, int(220 * a)), width=px(2))
                draw_text(d, (cx, 696), txt, 28, col, "Semibold", anchor="mm", alpha=int(255 * a))
            yield finish(fr, ov)

    write_clip(OUT / f"{id_}.mp4", frames(), n)
    return [prov(LRV, 10, 16.1)]


def r01b_raw_fisheye_pip():
    id_ = "R01b_raw_fisheye_pip"
    n = nframes(id_)

    def frames():
        for fr in _lrv_base(25, 6.5):
            yield fr

    write_clip(OUT / f"{id_}.mp4", frames(), n)
    return [prov(LRV, 25, 31.3)]


def r03a_lens_order_ab():
    id_ = "R03a_lens_order_ab"
    n = nframes(id_)
    ss = 14.0
    pw, ph = 624, 351
    fc = (f"[0:v]fps=30,split=4[a][b][c][d];"
          f"[a]v360=input={V360_IN}:output=flat:h_fov=82:yaw=0:w={pw}:h={ph}:interp=lanczos[fixed];"
          f"[b]crop=832:832:832:0[r];[c]crop=832:832:0:0[l];[r][l]hstack[sw];"
          f"[sw]v360=input={V360_IN}:output=flat:h_fov=82:yaw=0:w={pw}:h={ph}:interp=lanczos[bug];"
          f"[d]nullsink;[bug][fixed]hstack,format=rgb24[v]")
    # 'nullsink' is not a filter: drop the unused split output instead
    fc = (f"[0:v]fps=30,split=3[a][b][c];"
          f"[a]v360=input={V360_IN}:output=flat:h_fov=82:yaw=0:w={pw}:h={ph}:interp=lanczos[fixed];"
          f"[b]crop=832:832:832:0[r];[c]crop=832:832:0:0[l];[r][l]hstack[sw];"
          f"[sw]v360=input={V360_IN}:output=flat:h_fov=82:yaw=0:w={pw}:h={ph}:interp=lanczos[bug];"
          f"[bug][fixed]hstack,format=rgb24[v]")
    s_bug, s_fix = "[0:v:0][0:v:1]hstack", "[0:v:1][0:v:0]hstack"

    def frames():
        for k, fr in enumerate(ff_frames(["-ss", f"{ss}", "-t", "6.4", "-i", str(LRV)], fc, w=2 * pw, h=ph)):
            t = k / FPS
            base = Image.new("RGB", (W, H), BG)
            bg = background().resize((W, H), Image.LANCZOS)
            base.paste(bg, (0, 0))
            base.paste(fr.crop((0, 0, pw, ph)), (12, 92))
            base.paste(fr.crop((pw, 0, 2 * pw, ph)), (644, 92))
            ov, d = new_overlay()
            for x0, col in ((12, CORAL), (644, MINT)):
                d.rounded_rectangle((px(x0), px(92), px(x0 + pw), px(92 + ph)), radius=px(4), outline=rgba(col, 230), width=px(4))
            a1 = ease((t - 0.3) / 0.4)
            draw_text(d, (324, 482), "FRONT? (bug)", 36, CORAL, "Bold", anchor="mm", alpha=int(255 * a1))
            draw_text(d, (956, 482), "FRONT (fixed)", 36, MINT, "Bold", anchor="mm", alpha=int(255 * a1))
            draw_text(d, (324, 528), "swapped lens halves → the rider", 26, DIM, anchor="mm", alpha=int(255 * a1))
            draw_text(d, (956, 528), "file order → the road ahead", 26, DIM, anchor="mm", alpha=int(255 * a1))
            # type-on code strings
            for x0, txt, col, t0, rate in ((324, s_bug, CORAL, 0.8, 16.0), (956, s_fix, MINT, 1.8, 14.0)):
                k_ch = int(max(0.0, t - t0) * rate)
                shown = txt[:k_ch]
                if shown:
                    tw = text_w(txt, 30, "Bold", True)
                    d.rounded_rectangle((px(x0 - tw / 2 - 18), px(560), px(x0 + tw / 2 + 18), px(612)), radius=px(12), fill=(5, 7, 13, 225),
                                        outline=rgba(col, 200), width=px(2))
                    draw_text(d, (x0 - tw / 2, 586), shown + ("▌" if k_ch < len(txt) else ""), 30, col, "Bold", True, anchor="lm")
            b = ease((t - 3.4) / 0.5)
            if b > 0:
                draw_text(d, (640, 664), "one line swapped · the fix shipped in Phase 1", 28, WHITE, "Semibold", anchor="mm", alpha=int(255 * b))
            yield finish(base, ov)

    write_clip(OUT / f"{id_}.mp4", frames(), n)
    return [prov(LRV, ss, ss + 6.3, note="same real frame reframed twice at yaw=0: halves in file order (fixed) vs halves swapped (the old order)")]


def r03b_raw_vs_leveled_4angle():
    id_ = "R03b_raw_vs_leveled_4angle"
    n = nframes(id_)
    ss, dur = 10.0, 6.1
    cmd = WORK / "cmd" / "lrv019_s10_pitch.cmd"
    cmd.parent.mkdir(parents=True, exist_ok=True)
    meta = run_imu_cmd(LRV, cmd, ss, dur, 1.0, "pitch", 0.1)
    if not meta.get("has_imu"):
        raise RuntimeError("no IMU: use fallback 2")
    series = meta["series"]
    base_fc = (
        f"[0:v]fps=30,split=5[raw][a][b][c][d];"
        + "".join(f"[{l}]v360=input={V360_IN}:output=flat:h_fov=82:yaw={y}:w=320:h=180:interp=lanczos[v{i}];"
                  for i, (l, y) in enumerate(zip("abcd", (0, 90, 180, -90))))
        + "[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0[grid];"
        "[raw]scale=640:320:flags=lanczos[rs];[rs]pad=640:720:0:200:color=0x05070D[l];[grid]pad=640:720:0:180:color=0x05070D[r];"
        "[l][r]hstack,format=rgb24[v]")
    ts_ = [s_[0] - ss for s_ in series]
    vals_ = [s_[1] for s_ in series]
    src = ["-ss", f"{ss}", "-t", f"{dur}", "-i", str(LRV)]
    A = ff_frames(src, base_fc)
    names = [("FRONT", 0, 0), ("RIGHT", 320, 0), ("REAR", 0, 180), ("LEFT", 320, 180)]
    ts, vals = ts_, vals_
    lo, hi = -26.0, -8.0

    def frames():
        for k, fa in enumerate(A):
            t = k / FPS
            fr = fa
            ov, d = new_overlay()
            # labels on each panel
            for nm, px_, py_ in names:
                x0, y0 = 640 + px_ + 8, 180 + py_ + 8
                tw = text_w(nm, 26, "Bold")
                d.rounded_rectangle((px(x0), px(y0), px(x0 + tw + 20), px(y0 + 38)), radius=px(10), fill=(5, 7, 13, 190))
                draw_text(d, (x0 + 10, y0 + 19), nm, 26, WHITE, "Bold", anchor="lm")
            # wipe line + status
            draw_text(d, (960, 120), "4 DIRECTIONS · same clip", 34, MINT, "Bold", anchor="mm")
            draw_text(d, (960, 148), "flat views at yaw 0 / 90 / 180 / 270", 26, DIM, anchor="mm")
            draw_text(d, (320, 120), "RAW dual-fisheye", 34, WHITE, "Bold", anchor="mm")
            draw_text(d, (320, 148), "exactly as the camera shot it", 26, DIM, anchor="mm")
            draw_text(d, (320, 566), "left circle: rider · right: road", 26, DIM, anchor="mm")
            # roll trace
            gx0, gx1, gy0, gy1 = 668, 1252, 596, 690
            d.rounded_rectangle((px(gx0 - 8), px(gy0 - 10), px(gx1 + 8), px(gy1 + 10)), radius=px(12), fill=(5, 7, 13, 170), outline=rgba(AMBER, 120), width=px(2))
            pts = [(gx0 + (gx1 - gx0) * tt / dur, gy1 - (gy1 - gy0) * (v - lo) / (hi - lo)) for tt, v in zip(ts, vals)]
            d.line([(px(x), px(y)) for x, y in pts], fill=rgba(AMBER, 230), width=px(3), joint="curve")
            cur = min(len(vals) - 1, int(t / dur * (len(vals) - 1)))
            xx, yy = pts[cur]
            d.line((px(xx), px(gy0 - 6), px(xx), px(gy1 + 6)), fill=rgba(WHITE, 220), width=px(2))
            d.ellipse((px(xx - 7), px(yy - 7), px(xx + 7), px(yy + 7)), fill=rgba(AMBER, 255), outline=rgba(WHITE, 255), width=px(2))
            draw_text(d, (gx0 + 6, gy0 + 4), f"real IMU tilt {vals[cur]:+.1f}°", 26, AMBER, "Semibold", anchor="lm")
            yield finish(fr, ov)

    write_clip(OUT / f"{id_}.mp4", frames(), n)
    return [prov(LRV, ss, ss + dur, note="4 flat views via the pipeline's own v360 numbers (dfisheye ih_fov=193, flat h_fov=82); roll trace = the clip's real 0x0300 IMU "
                 f"trailer decoded by vidx.m01_reframe.imu_gyro (one guarded subprocess import), window {meta['roll_window_deg']} deg, {meta['samples']} samples. "
                 "No leveled 'after' is shown: gyro leveling was tried on this handlebar mount and rejected (see report).")], {"leveling": "none_fallback2_real_trace", "imu": meta["roll_window_deg"]}


# --------------------------------------------------------------------------------------------------------------
def r04_four_direction_scan():
    id_ = "R04_four_direction_scan"
    n = nframes(id_)
    clip = "20251225_184"
    jl = FILM / "03_intel/shot_windows_v2" / f"{clip}.jsonl"
    rows = [json.loads(l) for l in open(jl)]
    byw = {r["window_id"].split("#")[1]: r for r in rows}
    fdir = FILM / "03_intel/frames" / clip
    kept = FILM / "01_flat_streams_v2/20251225_184_w0013-0048_y180.mp4"
    steps = 16  # 4 windows per second for 4 s
    pw, ph = 480, 270
    pos = {0: (20, 62), 90: (510, 62), 180: (20, 392), 270: (510, 392)}
    cache = {}

    def img(wn, yaw):
        key = (wn, yaw)
        if key not in cache:
            cache[key] = Image.open(fdir / f"{wn}_y{yaw:03d}.jpg").convert("RGB").resize((pw, ph), Image.LANCZOS)
        return cache[key]

    kept_frames = ff_frames(["-t", "3.2", "-i", str(kept)], vf=fit_16x9())
    kept_buf = list(kept_frames)
    used = []

    def frames():
        for k in range(n):
            t = k / FPS
            base = background().resize((W, H), Image.LANCZOS)
            if t < 4.0:
                wi = min(steps - 1, int(t * 4))
                wn = f"w{wi:04d}"
                r = byw[wn]
                if wn not in used:
                    used.append(wn)
                dirs = {x["yaw"]: x for x in r["directions"]}
                best = r["best_yaw"]
                ov, d = new_overlay()
                for yaw, (x0, y0) in pos.items():
                    base.paste(img(wn, yaw), (x0, y0))
                    dd = dirs[yaw]
                    is_best = yaw == best
                    col = MINT if is_best else DIM
                    d.rounded_rectangle((px(x0), px(y0), px(x0 + pw), px(y0 + ph)), radius=px(4), outline=rgba(MINT if is_best else WHITE, 255 if is_best else 70),
                                        width=px(6 if is_best else 2))
                    name = {0: "FRONT", 90: "RIGHT", 180: "REAR", 270: "LEFT"}[yaw]
                    tw = text_w(f"yaw {yaw} · {name}", 26, "Bold")
                    d.rounded_rectangle((px(x0 + 8), px(y0 + 8), px(x0 + tw + 28), px(y0 + 46)), radius=px(10), fill=(5, 7, 13, 200))
                    draw_text(d, (x0 + 18, y0 + 27), f"yaw {yaw} · {name}", 26, WHITE, "Bold", anchor="lm")
                    sc = r["signals"]["direction_scores"].get(str(yaw))
                    line = f"clarity {dd['clarity']:.2f} · faces {dd['tags']['faces']} · score {sc:.2f}"
                    draw_text(d, (x0, y0 + ph + 20), line, 26, MINT if is_best else DIM, "Semibold" if is_best else "Regular", anchor="lm")
                    if is_best:
                        d.rounded_rectangle((px(x0 + pw - 96), px(y0 + 8), px(x0 + pw - 8), px(y0 + 46)), radius=px(19), fill=rgba(MINT, 255))
                        draw_text(d, (x0 + pw - 52, y0 + 27), "BEST", 26, BG, "Bold", anchor="mm")
                # right column
                draw_text(d, (1000, 120), "window", 26, DIM, anchor="lm")
                draw_text(d, (1000, 170), wn, 56, WHITE, "Bold", True, anchor="lm")
                draw_text(d, (1000, 240), f"t {r['t0']:.0f}–{r['t1']:.0f} s", 28, DIM, "Regular", True, anchor="lm")
                draw_text(d, (1000, 330), "best_yaw", 26, DIM, anchor="lm")
                draw_text(d, (1000, 378), str(best), 64, MINT, "Bold", True, anchor="lm")
                draw_text(d, (1000, 470), "4 directions", 28, WHITE, "Semibold", anchor="lm")
                draw_text(d, (1000, 506), "scored per window", 26, DIM, anchor="lm")
                draw_text(d, (1000, 600), f"clip {clip}", 26, DIM, "Regular", True, anchor="lm")
                yield finish(base, ov)
            else:
                kk = min(len(kept_buf) - 1, k - int(4.0 * FPS))
                fr = kept_buf[kk]
                f = ease((t - 4.0) / 0.35)
                fr = Image.blend(base, fr, f) if f < 1 else fr
                ov, d = new_overlay()
                a = ease((t - 4.4) / 0.4)
                scrim(d, 24, 628, 980, 704, int(190 * a), 20)
                pw_ = pill(d, 36, 640, "KEPT · 1080p HEVC", 34, MINT, "Bold", fill_a=int(60 * a), alpha=int(255 * a), pad=22)
                draw_text(d, (36 + pw_ + 22, 666), "yaw 180 · w0013–w0048", 28, WHITE, "Semibold", True, anchor="lm", alpha=int(255 * a))
                yield finish(fr, ov)

    write_clip(OUT / f"{id_}.mp4", frames(), n)
    pr = [prov(jl, note="clarity / faces / direction_scores / best_yaw read verbatim, windows w0000-w0015")]
    pr += [prov(fdir / f"w{i:04d}_y{y:03d}.jpg") for i in (0, steps - 1) for y in (0, 90, 180, 270)]
    pr.append(prov(kept, 0, 3.2))
    return pr


# --------------------------------------------------------------------------------------------------------------
def _audio_env(path, ss, dur, n, sr=16000):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{ss}", "-t", f"{dur}", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr),
                          "-f", "f32le", "-"], capture_output=True).stdout
    a = np.frombuffer(raw, dtype=np.float32)
    seg = max(1, len(a) // n)
    env = np.array([np.sqrt(np.mean(a[i * seg:(i + 1) * seg] ** 2)) if len(a[i * seg:(i + 1) * seg]) else 0.0 for i in range(n)])
    return env


def r05a_whisper_dialogue():
    id_ = "R05a_whisper_dialogue"
    n = nframes(id_)
    src, a0, _ = seg_window("seg_071")
    p = plan()
    idx, clip = seg_info("seg_071")
    # film-time start of seg_071 (clips overlap by their transition duration)
    t0 = 0.0
    for c in p["clips"][:idx]:
        t0 += (c["out_sec"] - c["in_sec"]) / c.get("speed", 1.0) - c.get("transition_dur_sec", 0.0)
    cues = [c for c in p["captions"] if c["cue_id"].startswith("cue_seg_071")]
    first = cues[0]["start_sec"]
    # anchor: the plan's first cue starts ~0.18 s into the clip (cf. cue_seg_001_0)
    off = first - 0.18
    rel = [(c["start_sec"] - off, c["end_sec"] - off, c["text"]) for c in cues]
    env = _audio_env(src, a0, 4.7, n)
    env = env / (env.max() + 1e-9)
    words = []
    for s, e, txt in rel:
        ws = txt.split()
        for i, w_ in enumerate(ws):
            words.append((s + (e - s) * i / len(ws), w_, s, e))
    vf = fit_16x9()

    def frames():
        for k, fr in enumerate(ff_frames(["-ss", f"{a0}", "-t", "4.8", "-i", str(src)], vf=vf)):
            t = k / FPS
            ov, d = new_overlay()
            scrim(d, 0, 520, 1280, 720, 175, 0)
            # waveform strip (bars up to the playhead)
            for i in range(0, n, 2):
                x = 40 + (1200 * i / n)
                hgt = 6 + 44 * env[i]
                col = CYAN if i <= k else (90, 105, 130)
                d.rectangle((px(x), px(690 - hgt), px(x + 5), px(690)), fill=rgba(col, 235))
            # transcript revealed word-by-word
            active = [c_ for c_ in rel if c_[0] - 0.05 <= t <= c_[1] + 0.9]
            for s, e, txt in active[-1:]:
                if True:
                    shown = [w_ for ts, w_, s2, e2 in words if s2 == s and ts <= t]
                    line = " ".join(shown)
                    if line:
                        draw_text(d, (640, 590), line, 44, WHITE, "Bold", anchor="mm")
            draw_text(d, (40, 540), "LIVE TRANSCRIPT", 26, MINT, "Bold", anchor="lm")
            draw_text(d, (1240, 540), "local Whisper · no cloud", 26, DIM, anchor="rm")
            yield finish(fr, ov)

    write_clip(OUT / f"{id_}.mp4", frames(), n)
    return [prov(src, a0, a0 + 4.7, note="audio waveform from the clip's own audio"),
            prov(PLAN_JSON, note=f"captions cue_seg_071_0/1 verbatim: {[c['text'] for c in cues]}; word times spread evenly across each real cue")]


def r05b_vlm_grounding():
    id_ = "R05b_vlm_grounding"
    n = nframes(id_)
    shots = [("seg_125", "RIDER SELFIE"), ("seg_147", "CAMPFIRE"), ("seg_048", "CHECHI'S SHOP")]
    seg_len = n // 3
    infos = []
    provs = []
    for sid, lab in shots:
        path, a, b = seg_window(sid, 0.5, 2.0)
        _, c = seg_info(sid)
        bt = grounding_beat(sid)
        infos.append((sid, lab, path, a, c["whats_happening"], bt))
        provs.append(prov(path, a, a + 1.9, note=f"{sid}: plan whats_happening + visual_grounding vlm_scene/verdict verbatim"))
    provs.append(prov(GROUNDING))
    provs.append(prov(PLAN_JSON))

    def gen_seg(i):
        sid, lab, path, a, whats, bt = infos[i]
        return ff_frames(["-ss", f"{a}", "-t", "2.0", "-i", str(path)], vf=fit_16x9() + "," + ("eq=1" if False else "null"))

    def frames():
        for i, (sid, lab, path, a, whats, bt) in enumerate(infos):
            cnt = seg_len if i < 2 else n - 2 * seg_len
            for k, fr in enumerate(gen_seg(i)):
                if k >= cnt:
                    break
                t = k / FPS
                ov, d = new_overlay()
                scrim(d, 0, 470, 1280, 720, 190, 0)
                draw_text(d, (40, 496), f"SHOT {i + 1} / 3 · {lab}", 26, MINT, "Bold", anchor="lm")
                a1 = ease((t - 0.15) / 0.3)
                draw_text(d, (40, 538), "Qwen3-VL saw:", 26, DIM, anchor="lm", alpha=int(255 * a1))
                vl = wrap_text(bt["vlm_scene"].split(" | ")[0], 30, 1200, "Semibold")
                draw_text(d, (260, 538), vl[0] if vl else "", 30, WHITE, "Semibold", anchor="lm", alpha=int(255 * a1))
                wl = wrap_text("film plan: " + whats.split(" | ")[0], 26, 1200)
                draw_text(d, (40, 582), wl[0] + ("…" if len(wl) > 1 else ""), 26, DIM, anchor="lm", alpha=int(255 * a1))
                checks = [("upright", bt["upright_ok"]), ("subjects", bt["subjects_ok"]), ("framing", bt["framing_ok"]), ("story", bt["story_ok"])]
                x = 40
                for j, (nm, ok) in enumerate(checks):
                    b2 = ease((t - 0.5 - 0.12 * j) / 0.25)
                    col = MINT if ok else CORAL
                    txt = f"{nm} {'✓' if ok else '✗'}"
                    wd = pill(d, x, 628, txt, 28, col, "Bold", fill_a=int(60 * b2), alpha=int(255 * b2), pad=16)
                    x += wd + 14
                yield finish(fr, ov)

    write_clip(OUT / f"{id_}.mp4", frames(), n)
    return provs


# --------------------------------------------------------------------------------------------------------------
def _yaml_lines(beat_id):
    p = REPO / "configs/story_v090_full_6ch_film.yaml"
    lines = p.read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip() == f"- id: {beat_id}")
    end = start + 1
    while end < len(lines) and not lines[end].startswith("  - id:"):
        end += 1
    return lines, start, end


def r06_yaml_to_shot_chechi():
    id_ = "R06_yaml_to_shot_chechi"
    n = nframes(id_)
    beat = "ch2_47_unspoken_dreams"
    lines, s0, s1 = _yaml_lines(beat)
    blk = lines[s0:s1]
    need = {"- id:": 0, "in_sec:": 0, "out_sec:": 0, "vo:": 0, "grade:": 0}
    shown = []  # (text, key)
    for l in blk:
        st = l.strip()
        key = next((k for k in ("- id:", "in_sec:", "out_sec:", "vo:", "grade:") if st.startswith(k)), None)
        if key:
            shown.append((l[4:] if l.startswith("    ") else l[2:], key, l))
    import textwrap
    disp = []
    for txt, key, raw in shown:
        if key == "vo:":
            for j, ln in enumerate(textwrap.wrap(txt, width=26, subsequent_indent="   ")):
                disp.append((ln, "vo"))
        else:
            disp.append((txt.replace("- id:", "id:"), key))
    path, a, b = seg_window("seg_048", 0.0, 7.0)
    chain = seg_chain("seg_048")
    vf = f"scale=760:428:flags=lanczos,{chain},fps=30,format=rgb24"
    gx, gy, gw, gh = 500, 146, 760, 428
    fr_src = ff_frames(["-ss", f"{a}", "-t", "7.1", "-i", str(path)], vf=vf, w=760, h=428)

    def frames():
        for k, fr in enumerate(fr_src):
            t = k / FPS
            base = background().resize((W, H), Image.LANCZOS)
            base.paste(fr, (gx, gy))
            ov, d = new_overlay()
            d.rounded_rectangle((px(gx - 2), px(gy - 2), px(gx + gw + 2), px(gy + gh + 2)), radius=px(6), outline=rgba(MINT, 220), width=px(3))
            # editor card
            d.rounded_rectangle((px(16), px(100), px(486), px(100 + 52 + 38 * len(disp) + 24)), radius=px(18), fill=(255, 255, 255, 18), outline=rgba(CYAN, 150), width=px(2))
            draw_text(d, (34, 128), "story_v090_full_6ch_film.yaml", 26, DIM, "Semibold", anchor="lm")
            ys = {}
            for i, (txt, key) in enumerate(disp):
                y = 176 + 38 * i
                a_i = ease((t - 0.2 - 0.12 * i) / 0.25)
                hl = key in ("vo", "grade:")
                if hl:
                    d.rounded_rectangle((px(24), px(y - 17), px(478), px(y + 17)), radius=px(8), fill=rgba(AMBER if key == "vo" else MINT, int(55 * a_i)))
                draw_text(d, (34, y), txt, 26, (AMBER if key == "vo" else MINT) if hl else WHITE, "Bold" if hl else "Regular", True, anchor="lm", alpha=int(255 * a_i))
                ys.setdefault(key, y)
            # connectors from vo / grade lines to the picture
            c = ease((t - 1.6) / 0.8)
            for key, col, ty in (("vo", AMBER, gy + 90), ("grade:", MINT, gy + gh - 90)):
                y0 = ys[key]
                pts = [(480, y0), (490, y0), (gx - 8, ty)]
                tot = sum(math.dist(pts[i], pts[i + 1]) for i in range(2))
                run = tot * c
                cur = [pts[0]]
                for i in range(2):
                    sl = math.dist(pts[i], pts[i + 1])
                    if run >= sl:
                        cur.append(pts[i + 1]); run -= sl
                    else:
                        kk = run / sl
                        cur.append((pts[i][0] + (pts[i + 1][0] - pts[i][0]) * kk, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * kk)); break
                d.line([(px(x), px(y)) for x, y in cur], fill=rgba(col, 230), width=px(3))
                if c > 0:
                    ex, ey = cur[-1]
                    d.ellipse((px(ex - 7), px(ey - 7), px(ex + 7), px(ey + 7)), fill=rgba(col, 255))
            lab = ease((t - 2.6) / 0.4)
            draw_text(d, (gx, gy + gh + 36), "→ vo + grade compile to this shot", 28, WHITE, "Semibold", anchor="lm", alpha=int(255 * lab))
            draw_text(d, (gx, gy + gh + 74), "film plan seg_048 · morning_kodak_warmth", 26, DIM, anchor="lm", alpha=int(255 * lab))
            yield finish(base, ov)

    write_clip(OUT / f"{id_}.mp4", frames(), n)
    return [prov(path, a, b, note="graded with the real v0.9.0 chain for seg_048"),
            prov(REPO / "configs/story_v090_full_6ch_film.yaml", note=f"beat {beat}, lines {s0 + 1}-{s1}; vo wrapped for display"),
            prov(FILM / "06_render/plan_v090_full_6ch_film_1_1x_16x9_filter_graph.txt", note="grade chain for clip index 47"),
            prov(LUTS / "morning_kodak_warmth_v3.cube")]


# --------------------------------------------------------------------------------------------------------------
def r07_ducking_and_lufs():
    id_ = "R07_ducking_and_lufs"
    n = nframes(id_)
    master = X / "work/audio/master.wav"
    vo = X / "narration/scene_07.wav"
    rep = json.loads((X / "build_report.json").read_text())
    lufs = rep["integrated_lufs"]
    t_start, dur = 119.6, 7.3
    sr = 16000

    def rd(path, ss, du):
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{max(0, ss)}", "-t", f"{du}", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                             capture_output=True).stdout
        return np.frombuffer(raw, dtype=np.float32).copy()

    m = rd(master, t_start, dur)
    v0 = 109.9  # scene 07 voice start (frozen timeline)
    v = rd(vo, t_start - v0, dur)
    L_ = min(len(m), len(v))
    m, v = m[:L_], np.pad(v[:L_], (0, 0))
    v = np.pad(v, (0, len(m) - len(v)))
    # best lag within +-60 ms, then least-squares gain
    best = (0.0, 0)
    for lag in range(-960, 961, 16):
        a_ = m[max(0, lag): len(m) + min(0, lag)]
        b_ = v[max(0, -lag): len(v) + min(0, -lag)]
        c_ = float(np.dot(a_, b_) / (np.linalg.norm(a_) * np.linalg.norm(b_) + 1e-9))
        if c_ > best[0]:
            best = (c_, lag)
    lag = best[1]
    v = np.roll(v, lag)
    g = float(np.dot(m, v) / (np.dot(v, v) + 1e-9))
    res = m - g * v
    seg = len(m) // n
    ev = np.array([np.sqrt(np.mean((g * v)[i * seg:(i + 1) * seg] ** 2)) for i in range(n)])
    em = np.array([np.sqrt(np.mean(res[i * seg:(i + 1) * seg] ** 2)) for i in range(n)])
    scale = max(ev.max(), em.max()) + 1e-9
    ev, em = np.sqrt(ev / scale), np.sqrt(em / scale)  # perceptual-ish compression
    x0, x1, yc = 60, 900, 360
    bg0 = background().resize((W, H), Image.LANCZOS)

    def frames():
        for k in range(n):
            t = k / FPS
            ov, d = new_overlay()
            draw_text(d, (60, 78), "scene 07 · voice vs music", 32, WHITE, "Bold", anchor="lm")
            draw_text(d, (60, 112), "this explainer's own master", 26, DIM, anchor="lm")
            d.rounded_rectangle((px(x0 - 14), px(150), px(x1 + 14), px(600)), radius=px(18), fill=(255, 255, 255, 12), outline=rgba(WHITE, 60), width=px(2))
            d.line((px(x0), px(yc), px(x1), px(yc)), fill=rgba(WHITE, 50), width=px(2))
            colw = (x1 - x0) / n
            for i in range(min(k + 1, n)):
                xa = x0 + i * colw
                hm = 215 * em[i]
                hv = 215 * ev[i]
                d.rectangle((px(xa), px(yc - hm), px(xa + colw + 0.6), px(yc + hm)), fill=rgba(AMBER, 120))
                d.rectangle((px(xa), px(yc - hv), px(xa + colw + 0.6), px(yc + hv)), fill=rgba(CYAN, 150))
            xp = x0 + k * colw
            d.line((px(xp), px(150), px(xp), px(600)), fill=rgba(WHITE, 230), width=px(3))
            # legend
            pill(d, x0, 616, "VOICE", 28, CYAN, "Bold", fill_a=60)
            pill(d, x0 + 150, 616, "MUSIC (master minus voice)", 28, AMBER, "Bold", fill_a=60)
            # meter
            mx0, mx1, my0, my1 = 960, 1220, 150, 600
            d.rounded_rectangle((px(mx0), px(my0), px(mx1), px(my1)), radius=px(18), fill=(255, 255, 255, 12), outline=rgba(MINT, 160), width=px(2))
            draw_text(d, ((mx0 + mx1) / 2, 192), "MASTER", 28, DIM, "Semibold", anchor="mm")
            a1 = ease((t - 0.3) / 0.8)
            val = lufs
            draw_text(d, ((mx0 + mx1) / 2, 300), f"{val:.2f}".replace("-", "−"), 62, MINT, "Bold", True, anchor="mm", alpha=int(255 * a1))
            draw_text(d, ((mx0 + mx1) / 2, 356), "LUFS", 34, WHITE, "Semibold", anchor="mm", alpha=int(255 * a1))
            bh = 150 * a1
            d.rounded_rectangle((px(mx0 + 40), px(540 - 150), px(mx1 - 40), px(540)), radius=px(10), outline=rgba(WHITE, 70), width=px(2))
            if bh > 12:
                d.rounded_rectangle((px(mx0 + 44), px(540 - bh + 4), px(mx1 - 44), px(536)), radius=px(8), fill=rgba(MINT, 200))
            draw_text(d, ((mx0 + mx1) / 2, 570), "target −14.0", 26, DIM, anchor="mm")
            yield finish(bg0, ov)

    write_clip(OUT / f"{id_}.mp4", frames(), n)
    return [prov(master, t_start, t_start + dur, note=f"master envelope; voice aligned at lag {lag / sr * 1000:.0f} ms, gain {g:.2f}, xcorr {best[0]:.2f}"),
            prov(vo, t_start - v0, t_start - v0 + dur, note="scene_07 narration voice envelope"),
            prov(X / "build_report.json", note=f"integrated_lufs {lufs}")]


# --------------------------------------------------------------------------------------------------------------
def _graded_input(seg_id, start_off, dur):
    path, a, b = seg_window(seg_id, start_off, dur)
    return path, a, min(b, a + dur), seg_chain(seg_id)


def r09_film_sizzle():
    id_ = "R09_film_sizzle"
    n = nframes(id_)
    ids = ["seg_041", "seg_048", "seg_051", "seg_118", "seg_138", "seg_149"]
    each = 1.07
    inputs, parts, provs = [], [], []
    for i, sid in enumerate(ids):
        path, a, b, chain = _graded_input(sid, {"seg_051": 1.0, "seg_149": 0.0}.get(sid, 1.5), each)
        inputs += ["-ss", f"{a}", "-t", f"{each}", "-i", str(path)]
        parts.append(f"[{i}:v]{fit_16x9()}{',' + chain if chain else ''},format=yuv420p[s{i}]")
        provs.append(prov(path, a, a + each, segment=sid, grade=Path(seg_info(sid)[1]["color_grade_preset"]).name, chain_applied=bool(chain)))
    fc = ";".join(parts) + ";" + "".join(f"[s{i}]" for i in range(6)) + "concat=n=6:v=1:a=0[v]"
    cap = ["SUNRISE", "CHECHI'S SHOP", "NILGIRI ROAD", "TERRACES", "POONDI CAMPFIRE", "THE DANCE"]

    def frames():
        for k, fr in enumerate(ff_frames(inputs, fc)):
            i = min(5, int(k / (each * FPS)))
            t = (k - i * each * FPS) / FPS
            ov, d = new_overlay()
            a1 = ease(t / 0.25) * (1 - ease((t - 0.8) / 0.25))
            pill(d, 32, 650, cap[i], 28, WHITE, "Bold", fill_a=70, alpha=int(255 * max(a1, 0.0)), pad=18)
            yield finish(fr, ov)

    write_clip(OUT / f"{id_}.mp4", frames(), n)
    provs.append(prov(PLAN_JSON, note="in/out + grade preset per segment"))
    provs.append(prov(FILM / "06_render/plan_v090_full_6ch_film_1_1x_16x9_filter_graph.txt", note="real per-clip grade chains (seg_041 and seg_051 have no grade filters in the v0.9.0 graph)"))
    return provs


def r09b_grade_before_after():
    id_ = "R09b_grade_before_after"
    n = nframes(id_)
    path, a, b, chain = _graded_input("seg_048", 0.0, 5.4)
    fc = (f"[0:v]{fit_16x9()},split[a][b0];[b0]{chain},format=yuv420p[b];"
          "[a][b]blend=all_expr='if(lt(X,W*(0.5+0.38*sin(2*PI*T/5.2))),A,B)',format=rgb24[v]")
    wipe = lambda t: 0.5 + 0.38 * math.sin(2 * math.pi * t / 5.2)

    def frames():
        for k, fr in enumerate(ff_frames(["-ss", f"{a}", "-t", "5.4", "-i", str(path)], fc)):
            t = k / FPS
            x = 1280 * wipe(t)
            ov, d = new_overlay()
            d.rectangle((px(x - 1.5), px(0), px(x + 1.5), px(720)), fill=rgba(WHITE, 255))
            d.ellipse((px(x - 20), px(340), px(x + 20), px(380)), fill=rgba(WHITE, 255))
            for xx, txt, col, left in ((36, "SOURCE", AMBER, True), (1244, "GRADED", MINT, False)):
                tw = text_w(txt, 30, "Bold")
                x0 = xx if left else xx - tw - 32
                vis = (x > x0 + tw + 40) if left else (x < x0 - 8)
                al = 255 if vis else 70
                d.rounded_rectangle((px(x0), px(650), px(x0 + tw + 32), px(698)), radius=px(24), fill=(5, 7, 13, 200), outline=rgba(col, al), width=px(2))
                draw_text(d, (x0 + 16, 674), txt, 30, col, "Bold", anchor="lm", alpha=al)
            yield finish(fr, ov)

    write_clip(OUT / f"{id_}.mp4", frames(), n)
    return [prov(path, a, a + 5.4, note="SOURCE = ungraded stabilized clip; GRADED = real v0.9.0 chain (eq, colorbalance, lut3d morning_kodak_warmth_v3, eq, cas)"),
            prov(LUTS / "morning_kodak_warmth_v3.cube"),
            prov(FILM / "06_render/plan_v090_full_6ch_film_1_1x_16x9_filter_graph.txt", note="clip index 47")]


def r10_memories_montage():
    id_ = "R10_memories_montage"
    n = nframes(id_)
    pa, a1, b1, ca = _graded_input("seg_049", 0.0, 3.95)
    pb, a2, b2, cb = _graded_input("seg_138", 0.0, 4.0)
    d1, d2, xf = 3.95, 4.0, 0.45
    total = d1 + d2 - xf

    def push(i, dur):
        return (f"[{i}:v]{fit_16x9(1280, 720)},{(ca if i == 0 else cb)},scale=w='1280*(1+0.03*t/{dur})':h='-2':eval=frame:flags=bicubic,"
                f"crop=1280:720,format=yuv420p,setpts=PTS-STARTPTS[p{i}]")

    fc = (push(0, d1) + ";" + push(1, d2) + ";"
          f"[p0][p1]xfade=transition=fade:duration={xf}:offset={d1 - xf},format=rgb24[v]")
    frames = ff_frames(["-ss", f"{a1}", "-t", f"{d1 + 0.1}", "-i", str(pa), "-ss", f"{a2}", "-t", f"{d2 + 0.1}", "-i", str(pb)], fc)
    write_clip(OUT / f"{id_}.mp4", frames, n)
    return [prov(pa, a1, a1 + d1, segment="seg_049", note="Chechi's farewell, graded by the real chain"),
            prov(pb, a2, a2 + d2, segment="seg_138", note="Poondi campfire, graded by the real chain"),
            prov(PLAN_JSON), prov(FILM / "06_render/plan_v090_full_6ch_film_1_1x_16x9_filter_graph.txt")]


BUILDERS = {
    "R01_ride_montage": r01_ride_montage, "R01b_raw_fisheye_pip": r01b_raw_fisheye_pip, "R02_raw_dual_fisheye": r02_raw_dual_fisheye,
    "R03a_lens_order_ab": r03a_lens_order_ab, "R03b_raw_vs_leveled_4angle": r03b_raw_vs_leveled_4angle,
    "R04_four_direction_scan": r04_four_direction_scan, "R05a_whisper_dialogue": r05a_whisper_dialogue,
    "R05b_vlm_grounding": r05b_vlm_grounding, "R06_yaml_to_shot_chechi": r06_yaml_to_shot_chechi,
    "R07_ducking_and_lufs": r07_ducking_and_lufs, "R09_film_sizzle": r09_film_sizzle,
    "R09b_grade_before_after": r09b_grade_before_after, "R10_memories_montage": r10_memories_montage,
}
P0 = [i for i in BUILDERS if TABLE[i][1] == "P0"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    ids = a.only or list(BUILDERS)
    for rid in ids:
        t0 = time.time()
        res = BUILDERS[rid]()
        extra = None
        if isinstance(res, tuple):
            res, extra = res
        e = register(rid, res, extra=extra)
        print(f"{rid}: {e['duration_sec']}s  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
