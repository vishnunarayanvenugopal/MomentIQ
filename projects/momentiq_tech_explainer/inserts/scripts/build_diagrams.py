"""Build the 9 animated architecture diagrams (D00 .. D07) with Pillow + a piped ffmpeg writer."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from diagram_kit import (AMBER, BG, CORAL, CYAN, DIM, MINT, VIOLET, WHITE, Diagram, L, ImageDraw, draw_text, ease, icon_check,
                         icon_chip, icon_cloud, icon_lock, mix, pill, px, rgba, text_w, TEXT_LOG)
from manifest_util import OUT, TABLE, register

ACC = {"P1": CYAN, "P2": VIOLET, "P3": MINT, "P4": AMBER, "P5": VIOLET, "P6": CORAL}


def lab(top, sub=None, tsize=28, ssize=26, tcol=WHITE, mono_sub=False, tmono=False):
    out = [L(top, tsize, "Semibold" if not tmono else "Bold", tcol, tmono)]
    if sub:
        out.append(L(sub, ssize, "Regular", DIM, mono_sub))
    return out


# --------------------------------------------------------------------------
def overview_layout(dg: Diagram, y1, y2, h, fast=False, all_lit=False):
    xs = [40, 345, 650, 955]
    w = 285
    k = 0.3 if fast else 1.0
    phases = [
        ("src", "200 GB", "353 files · Drive", AMBER, xs[0], y1),
        ("p1", "Lens + Gyro", "PHASE 1", CYAN, xs[1], y1),
        ("p2", "4-dir crawl", "PHASE 2", VIOLET, xs[2], y1),
        ("p3", "ASR + VLM", "PHASE 3", MINT, xs[3], y1),
        ("p4", "Story compiler", "PHASE 4", AMBER, xs[0], y2),
        ("p5", "Voice + master", "PHASE 5", VIOLET, xs[1], y2),
        ("p6", "Gates", "PHASE 6", CORAL, xs[2], y2),
        ("film", "Film", "MomentIQ", MINT, xs[3], y2),
    ]
    t0 = 0.15 * k
    step = 0.3 if not fast else 0.1
    for i, (nid, top, sub, acc, x, y) in enumerate(phases):
        ta = t0 + i * step
        if nid == "src":
            lines = [L(top, 36, "Bold", WHITE), L(sub, 26, "Regular", DIM)]
        elif nid == "film":
            lines = [L(top, 36, "Bold", WHITE), L(sub, 26, "Semibold", acc)]
        else:
            lines = [L(sub, 26, "Semibold", acc, False), L(top, 30, "Bold", WHITE)]
        dg.node(nid, x, y, w, h, lines, acc, appear=ta, lit_at=ta + 0.15 if not all_lit else ta + 0.2)
    ids = [p[0] for p in phases]
    for i in range(7):
        a, b = ids[i], ids[i + 1]
        ta = t0 + i * step + 0.12
        pk = [(ta + 0.45, ta + 0.95)] if not fast else []
        if i == 3:  # wrap from P3 down-left into P4
            yb = (y1 + h + y2) / 2
            n3, n4 = dg.nodes["p3"], dg.nodes["p4"]
            pts = [n3.side("b"), (n3.side("b")[0], yb), (n4.side("t")[0], yb), n4.side("t")]
            dg.edge(a, b, ta, pts=pts, accent=dg.nodes[a].accent, packets=pk, dur=0.5)
        else:
            dg.edge(a, b, ta, accent=dg.nodes[a].accent, packets=pk)


def d00(dur):
    dg = Diagram("D00_pipeline_overview", "MomentIQ · pipeline overview", dur)
    overview_layout(dg, 150, 400, 170)
    # looping packet cascade after build
    return dg


def d00b(dur):
    dg = Diagram("D00b_local_only_rail", "MomentIQ · runs on your own machine", dur)
    overview_layout(dg, 105, 270, 125, fast=True, all_lit=True)

    def banner(cv, d, t):
        a = ease((t - 0.9) / 0.5)
        if a <= 0:
            return
        x0, y0, x1, y1 = 40, 450, 1240, 680
        d.rounded_rectangle((px(x0), px(y0), px(x1), px(y1)), radius=px(26), fill=rgba(MINT, int(22 * a)), outline=rgba(MINT, int(190 * a)), width=px(2))
        icon_lock(d, 150, 560, 110, MINT, int(255 * a))
        draw_text(d, (240, 540), "100% local · $0.00", 54, WHITE, "Bold", anchor="lm", alpha=int(255 * a))
        draw_text(d, (240, 598), "no cloud calls · no API keys", 28, DIM, "Regular", anchor="lm", alpha=int(255 * a))
        # cloud dims out with a coral slash
        dim = 1.0 - 0.8 * ease((t - 1.8) / 1.2)
        cx, cy = 1070, 545
        icon_cloud(d, cx, cy, 130, mix(BG, DIM, 1.0), int(255 * a * dim))
        sl = ease((t - 2.6) / 0.5)
        if sl > 0:
            d.line((px(cx - 60), px(cy - 50), px(cx - 60 + 120 * sl), px(cy - 50 + 100 * sl)), fill=rgba(CORAL, int(255 * a)), width=px(7))
        draw_text(d, (cx, 628), "cloud: unused", 26, CORAL, "Semibold", anchor="mm", alpha=int(255 * a * (0.5 + 0.5 * sl)))

    dg.extra(banner)
    return dg


def d01(dur):
    dg = Diagram("D01_phase1_lens_gyro", "Phase 1 · lens order + gyro leveling", dur)
    y1, h = 130, 140
    dg.node("insv", 35, y1, 235, h, [L(".insv", 34, "Bold", WHITE, True), L("2 lens streams", 26, "Regular", DIM)], AMBER, 0.15, lit_at=0.4)
    dg.node("hst", 310, y1, 345, h, [L("hstack", 30, "Bold", WHITE), L("[0:v:1][0:v:0]", 26, "Regular", CYAN, True)], CYAN, 0.6, lit_at=0.8)
    dg.node("v360", 695, y1, 300, h, [L("v360", 34, "Bold", WHITE, True), L("dfisheye → flat", 26, "Regular", DIM)], VIOLET, 1.1, lit_at=1.9)
    dg.node("flat", 1035, y1, 210, h, [L("Flat 16:9", 30, "Bold", WHITE), L("level view", 26, "Regular", DIM)], MINT, 1.5, lit_at=2.2)
    y2 = 400
    dg.node("imu", 35, y2, 300, h, [L("IMU trailer", 30, "Bold", WHITE), L("0x0300 · 1 kHz", 26, "Regular", DIM, True)], AMBER, 0.9, lit_at=1.1)
    dg.node("roll", 370, y2, 285, h, [L("gravity → roll", 30, "Bold", WHITE), L("per-frame angle", 26, "Regular", DIM)], AMBER, 1.2, lit_at=1.4)
    dg.node("sendcmd", 695, y2, 300, h, [L("sendcmd", 34, "Bold", WHITE, True), L("roll keyframes", 26, "Regular", DIM)], AMBER, 1.5, lit_at=1.7)
    dg.edge("insv", "hst", 0.5, accent=AMBER, packets=[(0.9, 1.3)])
    dg.edge("hst", "v360", 1.0, accent=CYAN, packets=[(1.4, 1.9)])
    dg.edge("v360", "flat", 1.4, accent=VIOLET, packets=[(2.0, 2.4)])
    dg.edge("imu", "roll", 1.1, accent=AMBER, packets=[(1.45, 1.8)])
    dg.edge("roll", "sendcmd", 1.4, accent=AMBER, packets=[(1.8, 2.2)])
    dg.edge("sendcmd", "v360", 1.7, sa="t", sb="b", accent=AMBER, packets=[(2.2, 2.6)])
    # connect the .insv to the IMU trailer (same file)
    n1, n2 = dg.nodes["insv"], dg.nodes["imu"]
    dg.edge("insv", "imu", 0.8, sa="b", sb="t", accent=AMBER, dashed=True, packets=[(1.2, 1.7)])

    def badge(cv, d, t):
        a = ease((t - 2.0) / 0.5)
        if a <= 0:
            return
        txt = "-hwaccel videotoolbox"
        tw = text_w(txt, 30, "Bold", True)
        x = 40
        d.rounded_rectangle((px(x), px(610), px(x + tw + 40 + 330), px(680)), radius=px(35), fill=rgba(MINT, int(36 * a)), outline=rgba(MINT, int(220 * a)), width=px(2))
        draw_text(d, (x + 20, 645), txt, 30, MINT, "Bold", True, anchor="lm", alpha=int(255 * a))
        draw_text(d, (x + 40 + tw, 645), "3.0–3.7× faster", 30, WHITE, "Semibold", anchor="lm", alpha=int(255 * a))

    dg.extra(badge)
    return dg


def d02(dur):
    dg = Diagram("D02_phase2_rolling_crawl", "Phase 2 · disk-safe rolling crawl", dur)
    w, h = 285, 118
    xs = [40, 345, 650, 955]
    y1, y2 = 118, 262
    t = [0.2, 0.6, 1.0, 1.4, 1.8, 2.2, 2.6, 3.0]
    dg.node("drive", xs[0], y1, w, h, [L("Google Drive", 30, "Bold"), L("105 remote masters", 26, "Regular", DIM)], AMBER, t[0], lit_at=t[0] + 0.2)
    dg.node("batch", xs[1], y1, w, h, [L("batch ≤ 5 GB", 30, "Bold"), L("one at a time", 26, "Regular", DIM)], CYAN, t[1], lit_at=t[1] + 0.2)
    dg.node("md5", xs[2], y1, w, h, [L("MD5 verify", 30, "Bold"), L("before any work", 26, "Regular", DIM)], MINT, t[2], lit_at=t[2] + 0.2)
    dg.node("yaw", xs[3], y1, w, h, [L("yaw 0/90/180/270", 28, "Bold"), L("4 directions", 26, "Regular", DIM)], VIOLET, t[3], lit_at=t[3] + 0.2)
    # row 2 left-to-right
    ws = [210, 290, 410, 200]
    x2 = [40, 290, 620, 1065]
    dg.node("score", x2[0], y2, ws[0], h, [L("score", 30, "Bold"), L("clarity · faces", 26, "Regular", DIM)], CYAN, t[4], lit_at=t[4] + 0.2)
    dg.node("best", x2[1], y2, ws[1], h, [L("best angle", 30, "Bold"), L("1080p HEVC", 26, "Regular", DIM)], MINT, t[5], lit_at=t[5] + 0.2)
    dg.node("sql", x2[2], y2, ws[2], h, [L("SQLite index", 30, "Bold"), L("shot_window_index.sqlite", 26, "Regular", DIM, True)], VIOLET, t[6], lit_at=t[6] + 0.2)
    dg.node("purge", x2[3], y2, ws[3], h, [L("purge", 30, "Bold"), L("master deleted", 26, "Regular", DIM)], CORAL, t[7], lit_at=t[7] + 0.2)
    ids = ["drive", "batch", "md5", "yaw"]
    for i in range(3):
        dg.edge(ids[i], ids[i + 1], t[i] + 0.15, accent=dg.nodes[ids[i]].accent, packets=[(3.4 + i * 0.25, 3.9 + i * 0.25)])
    yb = (y1 + h + y2) / 2
    ny, ns = dg.nodes["yaw"], dg.nodes["score"]
    dg.edge("yaw", "score", t[3] + 0.15, accent=VIOLET, pts=[ny.side("b"), (ny.side("b")[0], yb), (ns.side("t")[0], yb), ns.side("t")], dur=0.6,
            packets=[(4.2, 5.0)])
    ids2 = ["score", "best", "sql", "purge"]
    for i in range(3):
        dg.edge(ids2[i], ids2[i + 1], t[4 + i] + 0.15, accent=dg.nodes[ids2[i]].accent, packets=[(5.0 + i * 0.3, 5.5 + i * 0.3)])

    # disk gauge: free space dips by a 5 GB batch and recovers on purge; never touches the 10 GB floor
    gx0, gx1, gy = 60, 1220, 560

    def gauge(cv, d, t_):
        a = ease((t_ - 2.0) / 0.5)
        if a <= 0:
            return
        scale = lambda g: gx0 + (gx1 - gx0) * g / 40.0
        cycle = 2.3
        ph = ((t_ - 2.4) % cycle) / cycle if t_ > 2.4 else 0.0
        if t_ <= 2.4:
            free = 30.0
        elif ph < 0.40:
            free = 30.0 - 5.0 * ease(ph / 0.40)       # batch downloads
        elif ph < 0.70:
            free = 25.0 - 0.8 * ease((ph - 0.40) / 0.30)  # crawl working
        else:
            free = 24.2 + 5.8 * ease((ph - 0.70) / 0.30)  # purge returns it
        d.text((px(gx0), px(gy - 50)), "", font=None) if False else None
        draw_text(d, (gx0, gy - 46), "free disk", 28, WHITE, "Semibold", anchor="lm", alpha=int(255 * a))
        draw_text(d, (gx1, gy - 46), f"{free:4.1f} GiB", 32, MINT, "Bold", True, anchor="rm", alpha=int(255 * a))
        d.rounded_rectangle((px(gx0), px(gy), px(gx1), px(gy + 54)), radius=px(14), fill=rgba(WHITE, int(18 * a)), outline=rgba(WHITE, int(90 * a)), width=px(2))
        d.rounded_rectangle((px(gx0 + 3), px(gy + 3), px(scale(free)), px(gy + 51)), radius=px(11), fill=rgba(MINT, int(200 * a)))
        fx = scale(10.0)
        d.line((px(fx), px(gy - 14), px(fx), px(gy + 70)), fill=rgba(CORAL, int(255 * a)), width=px(4))
        draw_text(d, (fx + 12, gy + 98), "10 GB floor", 28, CORAL, "Semibold", anchor="lm", alpha=int(255 * a))
        draw_text(d, (gx1, gy + 98), "audit start: 30 GiB free", 26, DIM, "Regular", anchor="rm", alpha=int(255 * a))

    dg.extra(gauge)
    return dg


def d03(dur):
    dg = Diagram("D03_phase3_asr_vlm", "Phase 3 · ASR + vision-language", dur)
    ra, rb = 135, 330
    h = 125
    dg.node("audio", 35, ra, 190, h, [L("audio", 32, "Bold"), L("per clip", 26, "Regular", DIM)], AMBER, 0.15, lit_at=0.35)
    dg.node("whisper", 275, ra, 330, h, [L("mlx-whisper", 30, "Bold"), L("large-v3-turbo", 26, "Regular", DIM, True)], CYAN, 0.45, lit_at=0.8)
    dg.node("words", 655, ra, 285, h, [L("words", 30, "Bold"), L("+ timestamps", 26, "Regular", DIM)], CYAN, 0.8, lit_at=1.2)
    dg.node("frames", 35, rb, 190, h, [L("frames", 32, "Bold"), L("4 directions", 26, "Regular", DIM)], AMBER, 0.3, lit_at=0.5)
    dg.node("qwen", 275, rb, 330, h, [L("Qwen3-VL-4B", 30, "Bold"), L("4-bit MLX", 26, "Regular", DIM)], MINT, 0.6, lit_at=1.0)
    dg.node("caps", 655, rb, 285, h, [L("captions", 30, "Bold"), L("+ grounding", 26, "Regular", DIM)], MINT, 0.95, lit_at=1.35)
    cx, cw = 985, 260
    dg.node("sql", cx, 150, cw, 120, [L("SQLite", 32, "Bold"), L("shot index", 26, "Regular", DIM)], VIOLET, 1.3, lit_at=1.7)
    dg.node("query", cx, 345, cw, 105, [L("query", 32, "Bold", WHITE, True), L("by clip, time", 26, "Regular", DIM)], VIOLET, 1.7, lit_at=2.0)
    dg.node("lock", cx, 520, cw, 120, [L(".lock.yaml", 30, "Bold", WHITE, True), L("story picks", 26, "Regular", DIM)], AMBER, 2.0, lit_at=2.3)
    dg.edge("audio", "whisper", 0.35, accent=AMBER, packets=[(0.9, 1.2)])
    dg.edge("whisper", "words", 0.7, accent=CYAN, packets=[(1.25, 1.55)])
    dg.edge("frames", "qwen", 0.5, accent=AMBER, packets=[(1.05, 1.35)])
    dg.edge("qwen", "caps", 0.85, accent=MINT, packets=[(1.4, 1.7)])
    sq = dg.nodes["sql"]
    dg.edge("words", "sql", 1.2, accent=CYAN, pts=[dg.nodes["words"].side("r"), (cx - 22, 197), (cx, 197)], packets=[(1.75, 2.05)])
    dg.edge("caps", "sql", 1.35, accent=MINT, pts=[dg.nodes["caps"].side("r"), (cx - 22, 392), (cx - 22, 242), (cx, 242)], packets=[(1.9, 2.3)], dur=0.5)
    dg.edge("sql", "query", 1.65, sa="b", sb="t", accent=VIOLET, packets=[(2.3, 2.6)])
    dg.edge("query", "lock", 1.95, sa="b", sb="t", accent=VIOLET, packets=[(2.7, 3.0)])
    return dg


def d04(dur):
    dg = Diagram("D04_phase4_compiler", "Phase 4 · story compiler", dur)
    w, h = 360, 150
    xs = [40, 460, 880]
    y1, y2 = 150, 400
    dg.node("yaml", xs[0], y1, w, h, [L("story.yaml", 34, "Bold", WHITE, True), L("beats you write", 26, "Regular", DIM)], AMBER, 0.2, lit_at=0.4)
    dg.node("comp", xs[1], y1, w, h, [L("declarative", 30, "Bold"), L("compiler", 30, "Bold")], CYAN, 0.7, lit_at=0.95)
    dg.node("size", xs[2], y1, w, h, [L("voice-first sizing", 30, "Bold"), L("30 fps grid", 26, "Regular", DIM)], VIOLET, 1.2, lit_at=1.5)
    dg.node("plan", xs[0], y2, w, h, [L("EditPlan", 34, "Bold"), L("every cut, frame-exact", 26, "Regular", DIM)], MINT, 1.7, lit_at=2.0)
    dg.node("appr", xs[1], y2, w, h, [L("human approval", 30, "Bold"), L("you sign off", 26, "Regular", DIM)], AMBER, 2.15, lit_at=2.45)
    dg.node("render", xs[2], y2, w, h, [L("render", 34, "Bold"), L("film + audio", 26, "Regular", DIM)], CORAL, 2.6, lit_at=2.9)
    dg.edge("yaml", "comp", 0.55, accent=AMBER, packets=[(1.0, 1.4)])
    dg.edge("comp", "size", 1.05, accent=CYAN, packets=[(1.5, 1.9)])
    yb = (y1 + h + y2) / 2
    ns, np_ = dg.nodes["size"], dg.nodes["plan"]
    dg.edge("size", "plan", 1.55, accent=VIOLET, pts=[ns.side("b"), (ns.side("b")[0], yb), (np_.side("t")[0], yb), np_.side("t")], dur=0.6, packets=[(2.1, 2.9)])
    dg.edge("plan", "appr", 2.05, accent=MINT, packets=[(2.6, 3.0)])
    dg.edge("appr", "render", 2.5, accent=AMBER, packets=[(3.05, 3.45)])
    return dg


def d05(dur):
    dg = Diagram("D05_phase5_voice_master", "Phase 5 · voice + master", dur)
    w, h = 285, 135
    xs = [40, 345, 650, 955]
    y1, y2 = 130, 400
    dg.node("refs", xs[0], y1, w, h, [L("6 reference clips", 28, "Bold"), L("+ QLoRA", 26, "Regular", DIM)], AMBER, 0.2, lit_at=0.4)
    dg.node("tts", xs[1], y1, w, h, [L("Qwen3-TTS", 30, "Bold"), L("1.7B voice clone", 26, "Regular", DIM)], VIOLET, 0.6, lit_at=0.85)
    dg.node("clar", xs[2], y1, w, h, [L("Whisper", 30, "Bold"), L("clarity check", 26, "Regular", DIM)], CYAN, 1.0, lit_at=1.3)
    dg.node("voice", xs[3], y1, w, h, [L("voice", 34, "Bold"), L("narration stem", 26, "Regular", DIM)], MINT, 1.4, lit_at=1.7)
    dg.node("music", xs[0], y2, w, h, [L("music vault", 30, "Bold"), L("per-mood tracks", 26, "Regular", DIM)], AMBER, 1.1, lit_at=1.4)
    dg.node("duck", xs[1], y2, w, h, [L("sidechain duck", 30, "Bold"), L("voice wins", 26, "Regular", DIM)], VIOLET, 1.8, lit_at=2.1)
    dg.node("loud", xs[2], y2, w, h, [L("2-pass loudnorm", 28, "Bold"), L("one clean master", 26, "Regular", DIM)], CYAN, 2.2, lit_at=2.5)
    dg.node("lufs", xs[3], y2, w, h, [L("−14.0 LUFS", 32, "Bold", MINT), L("−1.5 dBTP", 28, "Semibold", WHITE)], MINT, 2.6, lit_at=2.9)
    for a, b, ta, pk in (("refs", "tts", 0.5, (1.0, 1.4)), ("tts", "clar", 0.9, (1.45, 1.8)), ("clar", "voice", 1.3, (1.85, 2.2))):
        dg.edge(a, b, ta, accent=dg.nodes[a].accent, packets=[pk])
    dg.edge("music", "duck", 1.5, accent=AMBER, packets=[(2.1, 2.5)])
    dg.edge("duck", "loud", 2.05, accent=VIOLET, packets=[(2.55, 2.9)])
    dg.edge("loud", "lufs", 2.45, accent=CYAN, packets=[(2.95, 3.3)])
    # voice -> duck (sidechain key): down then left, entering duck's top
    nv, nd = dg.nodes["voice"], dg.nodes["duck"]
    yb = (y1 + h + y2) / 2
    dg.edge("voice", "duck", 1.9, accent=MINT, pts=[nv.side("b"), (nv.side("b")[0], yb), (nd.side("t")[0], yb), nd.side("t")], dur=0.7,
            packets=[(2.4, 3.4)], label="key", label_at=0.5)
    return dg


def d06(dur):
    dg = Diagram("D06_phase6_gates", "Phase 6 · three fail-closed gates", dur)
    y, h = 150, 150
    g1, g2, g3 = 0.23 * dur, 0.57 * dur, 0.91 * dur
    xs = [40, 240, 490, 780, 1075]
    ws = [160, 210, 240, 245, 170]
    dg.node("render", xs[0], y, ws[0], h, [L("render", 30, "Bold"), L("film.mp4", 26, "Regular", DIM, True)], AMBER, 0.2, lit_at=0.4)
    dg.node("g1", xs[1], y, ws[1], h, [L("Gate 1", 32, "Bold"), L("technical", 26, "Regular", DIM)], CYAN, 0.7, lit_at=g1)
    dg.node("g2", xs[2], y, ws[2], h, [L("Gate 2", 32, "Bold"), L("edit judge ≥ 4.70", 26, "Regular", DIM)], VIOLET, 1.2, lit_at=g2)
    dg.node("g3", xs[3], y, ws[3], h, [L("Gate 3", 32, "Bold"), L("visual grounding", 26, "Regular", DIM)], AMBER, 1.7, lit_at=g3)
    dg.node("ship", xs[4], y, ws[4], h, [L("ship", 36, "Bold", WHITE), L("all gates", 26, "Regular", DIM)], MINT, 2.2, lit_at=g3 + 0.3, icon="check")
    dg.node("fix", 470, 470, 300, 125, [L("fix", 36, "Bold", CORAL), L("then re-render", 26, "Regular", DIM)], CORAL, 3.0, lit_at=4.9)
    chain = ["render", "g1", "g2", "g3", "ship"]
    times = [0.5, 1.0, 1.5, 2.0]
    packs = [[(g1 - 0.5, g1 - 0.05)], [(g2 - 0.5, g2 - 0.05)], [(g3 - 0.5, g3 - 0.05)], [(g3 + 0.1, g3 + 0.45)]]
    packs[0].insert(0, (0.7, 1.1))
    for i in range(4):
        dg.edge(chain[i], chain[i + 1], times[i], accent=dg.nodes[chain[i]].accent, packets=packs[i], dur=0.4)
    # reject loop: each gate -> fix, fix -> render
    fx = dg.nodes["fix"]
    for gid, off in (("g1", -90), ("g2", 0), ("g3", 90)):
        n = dg.nodes[gid]
        sx, sy = n.side("b")
        ty = fx.y - 18 + {"g1": -22, "g2": 0, "g3": -22}[gid]
        tx = fx.x + fx.w / 2 + off
        dg.edge(gid, "fix", 3.1 + (off + 90) / 600, accent=CORAL, dashed=True, pts=[(sx, sy), (sx, 400), (tx, 400), (tx, fx.y)], dur=0.5, width=3)
    nr = dg.nodes["render"]
    rp = [(fx.x, fx.y + fx.h / 2), (nr.x + nr.w / 2, fx.y + fx.h / 2), nr.side("b")]
    dg.edge("fix", "render", 3.6, accent=CORAL, dashed=True, pts=rp, dur=0.7, packets=[(g2 + 0.2, g2 + 1.5)], label="reject", label_at=0.35)

    def note(cv, d, t):
        a = ease((t - 4.4) / 0.6)
        if a <= 0:
            return
        draw_text(d, (1240, 560), "fails closed:", 28, CORAL, "Semibold", anchor="rm", alpha=int(255 * a))
        draw_text(d, (1240, 600), "no pass, no ship", 28, WHITE, "Regular", anchor="rm", alpha=int(255 * a))

    dg.extra(note)
    return dg


def d07(dur):
    dg = Diagram("D07_open_stack", "Open models on Apple Silicon", dur)
    w, h, y = 365, 215, 150
    xs = [40, 457, 875]
    dg.node("wh", xs[0], y, w, h, [L("Whisper", 34, "Bold"), L("large-v3-turbo", 26, "Regular", DIM, True), L("speech → words", 26, "Regular", CYAN)], CYAN, 0.3, lit_at=1.5)
    dg.node("vl", xs[1], y, w, h, [L("Qwen3-VL", 34, "Bold"), L("4B · 4-bit MLX", 26, "Regular", DIM), L("frames → captions", 26, "Regular", MINT)], MINT, 0.7, lit_at=1.8)
    dg.node("tts", xs[2], y, w, h, [L("Qwen3-TTS", 34, "Bold"), L("1.7B · voice clone", 26, "Regular", DIM), L("text → voice", 26, "Regular", VIOLET)], VIOLET, 1.1, lit_at=2.1)
    base = dg.node("base", 40, 470, 1200, 160, [L("Apple Silicon · M4 Pro · MLX", 40, "Bold"), L("unified memory · on this laptop", 28, "Regular", DIM)], AMBER, 1.6, lit_at=2.4, icon="chip")
    for i, nid in enumerate(("wh", "vl", "tts")):
        n = dg.nodes[nid]
        cx = n.x + n.w / 2
        dg.edge(nid, "base", 2.0 + 0.2 * i, accent=n.accent, pts=[(cx, 470), (cx, n.y + n.h)], dur=0.4, packets=[(2.6 + 0.15 * i, 3.1 + 0.15 * i)])
    return dg


BUILDERS = {
    "D00_pipeline_overview": d00, "D00b_local_only_rail": d00b, "D01_phase1_lens_gyro": d01,
    "D02_phase2_rolling_crawl": d02, "D03_phase3_asr_vlm": d03, "D04_phase4_compiler": d04,
    "D05_phase5_voice_master": d05, "D06_phase6_gates": d06, "D07_open_stack": d07,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--still", help="write a PNG of the final frame instead of a video (debug)")
    a = ap.parse_args()
    ids = a.only or list(BUILDERS)
    for did in ids:
        dur = TABLE[did][2]
        dg = BUILDERS[did](dur)
        if a.still:
            dg.frame(dur - 0.05).save(Path(a.still) / f"{did}.png")
            continue
        t0 = time.time()
        n = dg.render(OUT / f"{did}.mp4")
        e = register(did, [])
        print(f"{did}: {n} frames, {e['duration_sec']}s, {time.time() - t0:.0f}s", flush=True)
    small = [(t, s) for t, s in TEXT_LOG if s < 26]
    print("text under 26px:", small)


if __name__ == "__main__":
    main()
