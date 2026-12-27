"""Build the 5 real-pipeline screen cards (S02, S05, S06, S08, S10): window chrome around VERBATIM real content.

Every text block is read from its source file once and copied exactly; paths and line ranges go into provenance.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import textwrap
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from diagram_kit import AMBER, BG, CORAL, CYAN, DIM, MINT, VIOLET, WHITE, H, W, background, draw_text, ease, pill, px, rgba, text_w
from manifest_util import FILM, OUT, REPO, TABLE, X, prov, register
from real_kit import finish, new_overlay, scrim, write_clip

FPS = 30
AUDIT = FILM / "03_intel/drive_200gb_audit_and_reprocess_plan.md"
INDEX = FILM / "03_intel/shot_window_index.sqlite"
YAML = REPO / "configs/story_v090_full_6ch_film.yaml"
GATE = FILM / "07_verify/v090_full_film_gate_summary.json"
SHEET = FILM / "07_verify/plan_v090_full_6ch_film_1_1x_16x9_cut_verify_sheet.jpg"
LEDGER = FILM / "cost_ledger.jsonl"


def nf(i):
    return int(round(TABLE[i][2] * FPS))


def window(d, x0, y0, x1, y1, title, accent=CYAN, a=1.0):
    d.rounded_rectangle((px(x0), px(y0), px(x1), px(y1)), radius=px(20), fill=(8, 12, 24, int(235 * a)), outline=rgba(accent, int(170 * a)), width=px(2))
    d.rounded_rectangle((px(x0), px(y0), px(x1), px(y0 + 46)), radius=px(20), fill=(255, 255, 255, int(16 * a)))
    for i, c in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
        d.ellipse((px(x0 + 20 + i * 26), px(y0 + 15), px(x0 + 36 + i * 26), px(y0 + 31)), fill=rgba(c, int(255 * a)))
    draw_text(d, ((x0 + x1) / 2, y0 + 24), title, 26, DIM, "Semibold", anchor="mm", alpha=int(255 * a))


def md_segments(txt):
    """Split a markdown line into (text, bold, mono) segments (** and ` markers removed, text otherwise verbatim)."""
    out, bold, mono, buf = [], False, False, ""
    i = 0
    while i < len(txt):
        if txt.startswith("**", i):
            if buf:
                out.append((buf, bold, mono)); buf = ""
            bold = not bold; i += 2; continue
        if txt[i] == "`":
            if buf:
                out.append((buf, bold, mono)); buf = ""
            mono = not mono; i += 1; continue
        buf += txt[i]; i += 1
    if buf:
        out.append((buf, bold, mono))
    return out


def draw_md(d, x, y, txt, size, max_w, color=WHITE, alpha=255, line_h=None):
    """Wrap + draw a markdown line with bold/mono runs; returns the y after the last line."""
    line_h = line_h or size * 1.38
    words = []
    for seg, b, m in md_segments(txt):
        for w_ in re.findall(r"\S+\s*", seg):
            words.append((w_, b, m))
    cx, cy = x, y
    for w_, b, m in words:
        wd = text_w(w_.rstrip(), size, "Bold" if b else "Regular", m)
        if cx + wd > x + max_w and cx > x:
            cx = x; cy += line_h
        draw_text(d, (cx, cy), w_.rstrip(), size, MINT if b else (AMBER if m else color), "Bold" if b else "Regular", m, anchor="lm", alpha=alpha)
        cx += text_w(w_, size, "Bold" if b else "Regular", m)
    return cy + line_h


# --------------------------------------------------------------------------------------------------------------
def s02():
    id_ = "S02_drive_audit_and_disk"
    n = nf(id_)
    lines = AUDIT.read_text().splitlines()
    picks = [i for i, l in enumerate(lines) if l.startswith("- **Library:**")] + \
            [i for i, l in enumerate(lines) if l.startswith("- **Disk:**")] + \
            [i for i, l in enumerate(lines) if l.startswith("**192 masters, 173.26 GB**")]
    texts = [(i + 1, lines[i]) for i in picks]
    # the Library bullet is long; keep it verbatim but only up to its first two sentences that carry the totals (cut at "(Originals" end)
    bg = background().resize((W, H), Image.LANCZOS)

    def frames():
        for k in range(n):
            t = k / FPS
            ov, d = new_overlay()
            window(d, 24, 56, 1256, 440, "drive_200gb_audit_and_reprocess_plan.md", CYAN)
            y = 112
            for j, (ln, txt) in enumerate(texts):
                a = ease((t - 0.2 - 0.45 * j) / 0.4)
                if a <= 0:
                    continue
                draw_text(d, (46, y + 4), f"L{ln}", 26, DIM, "Regular", True, anchor="lm", alpha=int(255 * a))
                body = txt[2:] if txt.startswith("- ") else txt
                y = draw_md(d, 120, y + 4, body, 26, 1110, alpha=int(255 * a), line_h=33) + 12
            # disk gauge (free GiB, audit value)
            a2 = ease((t - 1.6) / 0.5)
            gx0, gx1, gy = 60, 1220, 520
            if a2 > 0:
                free = 30.0 * ease((t - 1.6) / 1.2)
                sc = lambda g: gx0 + (gx1 - gx0) * g / 40.0
                draw_text(d, (gx0, gy - 40), "free disk at audit time", 28, WHITE, "Semibold", anchor="lm", alpha=int(255 * a2))
                draw_text(d, (gx1, gy - 40), f"{free:4.1f} GiB", 32, MINT, "Bold", True, anchor="rm", alpha=int(255 * a2))
                d.rounded_rectangle((px(gx0), px(gy), px(gx1), px(gy + 50)), radius=px(14), fill=rgba(WHITE, int(18 * a2)), outline=rgba(WHITE, int(90 * a2)), width=px(2))
                d.rounded_rectangle((px(gx0 + 3), px(gy + 3), px(max(gx0 + 12, sc(free))), px(gy + 47)), radius=px(11), fill=rgba(MINT, int(210 * a2)))
                fx = sc(10.0)
                d.line((px(fx), px(gy - 12), px(fx), px(gy + 66)), fill=rgba(CORAL, int(255 * a2)), width=px(4))
                draw_text(d, (fx + 12, gy + 92), "10 GB floor", 28, CORAL, "Semibold", anchor="lm", alpha=int(255 * a2))
                draw_text(d, (gx1, gy + 92), "30 GiB free · 93 % full (audit)", 26, DIM, anchor="rm", alpha=int(255 * a2))
            yield finish(bg, ov)

    write_clip(OUT / f"{id_}.mp4", frames(), n)
    return [prov(AUDIT, note=f"verbatim lines {[a for a, _ in texts]}: 353 files, 200.663 GB, 192 masters, 105 remote, 30 GiB free")]


def s05():
    id_ = "S05_sqlite_query"
    n = nf(id_)
    con = sqlite3.connect(f"file:{INDEX}?immutable=1", uri=True)
    q1 = "SELECT clip_key, COUNT(*) FROM windows GROUP BY 1;"
    q2 = "SELECT COUNT(*) FROM windows;"
    q3 = "SELECT COUNT(*) FROM directions;"
    r1 = con.execute(q1.rstrip(";")).fetchall()
    r2 = con.execute(q2.rstrip(";")).fetchall()
    r3 = con.execute(q3.rstrip(";")).fetchall()
    con.close()
    rows = [(q1, [f"{a}|{b}" for a, b in r1]), (q2, [str(r2[0][0])]), (q3, [str(r3[0][0])])]
    seq = []
    for q, res in rows:
        seq.append(("cmd", "sqlite> " + q))
        for r in res:
            seq.append(("out", r))
    bg = background().resize((W, H), Image.LANCZOS)

    def frames():
        for k in range(n):
            t = k / FPS
            ov, d = new_overlay()
            window(d, 24, 56, 1256, 700, "shot_window_index.sqlite · read-only (immutable=1)", VIOLET)
            y = 118
            shown = int(max(0.0, t - 0.15) * 12)
            for i, (kind, txt) in enumerate(seq[:shown]):
                col = CYAN if kind == "cmd" else (MINT if re.fullmatch(r"\d+", txt) else WHITE)
                if kind == "out" and re.fullmatch(r"\d+", txt):
                    draw_text(d, (60, y), txt, 34, MINT, "Bold", True, anchor="lm")
                else:
                    draw_text(d, (60, y), txt, 28, col, "Bold" if kind == "cmd" else "Regular", True, anchor="lm")
                y += 44 if kind == "cmd" else 38
            yield finish(bg, ov)

    write_clip(OUT / f"{id_}.mp4", frames(), n)
    return [prov(INDEX, note=f"queried once with immutable=1: {q1} / {q2} / {q3} -> {len(r1)} clip rows, windows={r2[0][0]}, directions={r3[0][0]}")]


def s06():
    id_ = "S06_story_yaml"
    n = nf(id_)
    lines = YAML.read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip() == "- id: ch2_47_unspoken_dreams")
    end = start + 1
    while end < len(lines) and not lines[end].startswith("  - id:"):
        end += 1
    keys = ("- id:", "src:", "in_sec:", "out_sec:", "role:", "vo:", "emotion:", "grade:", "music:", "whats:", "subjects:", "window_limits:")
    pick = [(i + 1, lines[i]) for i in range(start, end) if lines[i].strip().startswith(keys)]
    rows = []  # (lineno or None, text, key)
    for ln, txt in pick:
        key = next(k for k in keys if txt.strip().startswith(k))
        wrapped = textwrap.wrap(txt, width=68, subsequent_indent="        ", drop_whitespace=False) if len(txt) > 68 else [txt]
        for j, w_ in enumerate(wrapped):
            rows.append((ln if j == 0 else None, w_.rstrip(), key))
    bg = background().resize((W, H), Image.LANCZOS)
    lh = 33

    def frames():
        for k in range(n):
            t = k / FPS
            ov, d = new_overlay()
            window(d, 24, 56, 1256, 56 + 46 + 28 + lh * len(rows) + 20, "story_v090_full_6ch_film.yaml", AMBER)
            shown = int(max(0.0, t - 0.2) * 5)
            for i, (ln, txt, key) in enumerate(rows[:shown]):
                y = 56 + 46 + 28 + i * lh + lh / 2
                hl = key in ("vo:", "grade:")
                if hl:
                    d.rounded_rectangle((px(100), px(y - lh / 2 + 2), px(1240), px(y + lh / 2 - 2)), radius=px(8), fill=rgba(AMBER if key == "vo:" else MINT, 46))
                if ln is not None:
                    draw_text(d, (92, y), str(ln), 26, DIM, "Regular", True, anchor="rm")
                draw_text(d, (112, y), txt, 26, (AMBER if key == "vo:" else MINT) if hl else WHITE, "Bold" if hl else "Regular", True, anchor="lm")
            yield finish(bg, ov)

    write_clip(OUT / f"{id_}.mp4", frames(), n)
    return [prov(YAML, note=f"beat ch2_47_unspoken_dreams, verbatim lines {[a for a, _ in pick]} of {start + 1}-{end}; long lines wrapped for display")]


def s08():
    id_ = "S08_gate_summary_and_packet"
    n = nf(id_)
    g = json.loads(GATE.read_text())
    res = g["results"]
    v, j, vg = res["verify"], res["judge"], res["visual_grounding"]
    fails = g["failures"]
    judge_fail = next((f for f in fails if f.startswith("judge:")), "")
    sheet = Image.open(SHEET).convert("RGB")
    sw = 1280
    sheet = sheet.resize((sw, int(sheet.height * sw / sheet.width)), Image.LANCZOS)
    pan_px = 520  # slow pan down the verify sheet over 5 s
    bg = background().resize((W, H), Image.LANCZOS)

    def frames():
        for k in range(n):
            t = k / FPS
            if t < 5.0:
                y0 = int(pan_px * t / 5.0)
                fr = sheet.crop((0, y0, W, y0 + H))
                ov, d = new_overlay()
                scrim(d, 24, 628, 760, 704, 190, 18)
                draw_text(d, (44, 666), "judge packet · cut verify sheet", 30, WHITE, "Semibold", anchor="lm")
                if t > 4.6:
                    f = ease((t - 4.6) / 0.4)
                    fr = Image.blend(fr, bg, f)
                yield finish(fr, ov)
                continue
            tt = t - 5.0
            ov, d = new_overlay()
            window(d, 24, 56, 1256, 700, "v090_full_film_gate_summary.json", CORAL)
            rows = [
                ("verify", "PASS" if v["passed"] else "FAIL", MINT if v["passed"] else CORAL,
                 f"passed: {str(v['passed']).lower()}   integrated_lufs: {v['integrated_lufs']}   true_peak_dbtp: {v['true_peak_dbtp']}"),
                ("judge", "FAIL" if judge_fail else "PASS", CORAL if judge_fail else MINT,
                 f"overall: {j['overall']}   {judge_fail}"),
                ("visual grounding", "PASS" if vg["passed"] else "FAIL", MINT if vg["passed"] else CORAL,
                 f"passed: {str(vg['passed']).lower()}   framing_failures: {vg['framing_failures']}   beats_audited: {vg['beats_audited']}"),
            ]
            for i, (nm, verdict, col, detail) in enumerate(rows):
                a = ease((tt - 0.3 - 0.9 * i) / 0.45)
                if a <= 0:
                    continue
                y = 128 + i * 150
                d.rounded_rectangle((px(48), px(y), px(1232), px(y + 128)), radius=px(16), fill=rgba(col, int(26 * a)), outline=rgba(col, int(200 * a)), width=px(2))
                draw_text(d, (74, y + 36), nm.upper(), 34, WHITE, "Bold", anchor="lm", alpha=int(255 * a))
                pill(d, 1232 - 170, y + 14, verdict, 34, col, "Bold", fill_a=int(70 * a), alpha=int(255 * a), pad=22)
                dt = detail
                draw_text(d, (74, y + 88), dt, 26 if text_w(dt, 26, "Regular", True) < 1130 else 26, DIM, "Regular", True, anchor="lm", alpha=int(255 * a))
            st = ease((tt - 3.6) / 0.35)
            if st > 0 and fails:
                sc_ = 1.0 + 0.25 * (1 - st)
                d.rounded_rectangle((px(300), px(580), px(980), px(668)), radius=px(14), fill=(5, 7, 13, int(210 * st)), outline=rgba(CORAL, int(255 * st)), width=px(6))
                draw_text(d, (640, 624), "DOES NOT SHIP", 54, CORAL, "Heavy", anchor="mm", alpha=int(255 * st))
            yield finish(bg, ov)

    write_clip(OUT / f"{id_}.mp4", frames(), n)
    return [prov(SHEET, note="slow pan, 0-5 s"),
            prov(GATE, note=f"verbatim: verify.passed={v['passed']}, judge.overall={j['overall']}, failures[]={fails!r}, visual_grounding.framing_failures={vg['framing_failures']}")]


def s10():
    id_ = "S10_cost_ledger"
    n = nf(id_)
    rows = [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()]
    total = sum(r["estimated_usd"] for r in rows)
    assert abs(total) < 1e-12, f"ledger total is {total}, not $0.00"
    bg = background().resize((W, H), Image.LANCZOS)
    lh, vis = 40, 12
    y_top = 56 + 46 + 24

    def frames():
        for k in range(n):
            t = k / FPS
            ov, d = new_overlay()
            window(d, 24, 56, 1256, 640, "cost_ledger.jsonl", MINT)
            cnt = min(len(rows), int(t / (n / FPS) * (len(rows) + vis) * 1.0))
            first = max(0, cnt - vis)
            for i in range(first, cnt):
                y = y_top + (i - first) * lh + lh / 2
                r = rows[i]
                draw_text(d, (60, y), f"{i + 1:>3}", 26, DIM, "Regular", True, anchor="lm")
                draw_text(d, (130, y), r["stage"], 28, CYAN, "Bold", True, anchor="lm")
                draw_text(d, (1220, y), f"estimated_usd: {r['estimated_usd']}", 28, MINT, "Regular", True, anchor="rm")
            d.rounded_rectangle((px(24), px(640), px(1256), px(706)), radius=px(16), fill=rgba(MINT, 34), outline=rgba(MINT, 220), width=px(2))
            draw_text(d, (50, 673), "running total", 28, WHITE, "Semibold", anchor="lm")
            draw_text(d, (640, 673), f"{cnt} rows" if cnt < len(rows) else f"{len(rows)} rows", 28, DIM, "Regular", True, anchor="mm")
            draw_text(d, (1232, 673), "$0.00", 40, MINT, "Bold", True, anchor="rm")
            yield finish(bg, ov)

    write_clip(OUT / f"{id_}.mp4", frames(), n)
    return [prov(LEDGER, note=f"read once: {len(rows)} rows, sum(estimated_usd) = {total}")]


BUILDERS = {"S02_drive_audit_and_disk": s02, "S05_sqlite_query": s05, "S06_story_yaml": s06,
            "S08_gate_summary_and_packet": s08, "S10_cost_ledger": s10}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    for sid in a.only or list(BUILDERS):
        t0 = time.time()
        pr = BUILDERS[sid]()
        e = register(sid, pr)
        print(f"{sid}: {e['duration_sec']}s {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
