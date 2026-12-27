#!/usr/bin/env python3
"""T3 cards renderer for the Vantage LinkedIn video.

Input: plan.yaml only. Output: cards/png/<id>.png (1920x1080 RGBA, transparent except panels),
cards/manifest.json and cards/contact_sheet.jpg.

Every string drawn comes from plan.yaml. Proof-card needles are checked against the Vantage repo
(read-only) before anything is drawn.
"""
from __future__ import annotations

import json
import math
import re
import os
import sys
from pathlib import Path

import yaml
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
PLAN_PATH = HERE / "plan.yaml"
CARDS = HERE / "cards"
PNG_DIR = CARDS / "png"
# Vantage app checkout: VANTAGE_REPO env var if set, else plan.yaml meta.vantage_repo (the author's ~/Desktop/Vantage).
VANTAGE = Path(
    os.environ.get("VANTAGE_REPO") or yaml.safe_load(PLAN_PATH.read_text(encoding="utf-8"))["meta"]["vantage_repo"]
).expanduser()

W, H = 1920, 1080
MARGIN = 64
CAPTION_TOP = 840  # nothing non-transparent at y >= 840

SANS = "/System/Library/Fonts/SFNS.ttf"
MONO = "/System/Library/Fonts/SFNSMono.ttf"
MONO_FALLBACK = "/System/Library/Fonts/Menlo.ttc"

# Mark geometry from plan.yaml overlays.end_card.elements[0]: path M7 9.5 16 24 25 9.5h-3.4L16 18.2 10.4 9.5H7z
MARK_POLY = [(7, 9.5), (16, 24), (25, 9.5), (21.6, 9.5), (16, 18.2), (10.4, 9.5)]


# ----------------------------------------------------------------------------- plan and brand

def load_plan() -> dict:
    with PLAN_PATH.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def hexrgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def brand(plan: dict) -> dict[str, tuple[int, int, int]]:
    b = plan["meta"]["brand"]
    keys = ["ink", "paper", "tint", "violet", "violet_light", "mint", "amber", "muted"]
    return {k: hexrgb(b[k]) for k in keys}


# ----------------------------------------------------------------------------- provenance lint

def provenance_lint(plan: dict) -> int:
    """Assert every proof-card needle occurs verbatim in its Vantage source. Exit 1 on a miss."""
    checked = 0
    for card in plan["overlays"]["proof_cards"]:
        pairs = [(card["source"], n) for n in card.get("needles", [])]
        for extra in card.get("extra_sources", []) or []:
            pairs += [(extra["source"], n) for n in extra.get("needles", [])]
        for rel, needle in pairs:
            path = VANTAGE / rel
            try:
                text = path.read_text(encoding="utf-8")
            except OSError as exc:
                print(f"PROVENANCE FAIL: {card['id']}: cannot read {path}: {exc}")
                sys.exit(1)
            if needle not in text:
                print(f"PROVENANCE FAIL: {card['id']}: needle not found in {rel}: {needle!r}")
                sys.exit(1)
            checked += 1
    print(f"provenance lint passed: {checked} needles checked")
    return checked


# ----------------------------------------------------------------------------- fonts and text

_font_cache: dict[tuple, ImageFont.FreeTypeFont] = {}


def font(px: int, weight: str = "Semibold", mono: bool = False) -> ImageFont.FreeTypeFont:
    key = (px, weight, mono)
    if key in _font_cache:
        return _font_cache[key]
    if mono:
        try:
            f = ImageFont.truetype(MONO, px, index=0)
            f.set_variation_by_name(weight)
        except (OSError, ValueError):
            f = ImageFont.truetype(MONO_FALLBACK, px, index=0)
    else:
        f = ImageFont.truetype(SANS, px, index=0)
        f.set_variation_by_name(weight)
    _font_cache[key] = f
    return f


def tw(text: str, f, track: int = 0) -> float:
    if not track:
        return f.getlength(text)
    return sum(f.getlength(c) for c in text) + track * (len(text) - 1)


def line_h(f) -> int:
    asc, desc = f.getmetrics()
    return asc + desc


def wrap(text: str, f, max_w: int) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        cand = (cur + " " + word).strip()
        if not cur or f.getlength(cand) <= max_w:
            cur = cand
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def draw_text(base: Image.Image, x: int, y: int, text: str, f, fill, track: int = 0,
              shadow: tuple | None = None) -> int:
    """Draw one line with its ascender box top-left at (x, y). Returns the line height."""
    x, y = int(round(x)), int(round(y))
    lh = line_h(f)
    blur, off, salpha = shadow if shadow else (0, 0, 0.0)
    pad = 6 + (3 * blur + off + 2 if shadow else 0)
    width = int(math.ceil(tw(text, f, track))) + 2
    layer = Image.new("RGBA", (width + 2 * pad, lh + 2 * pad), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    if track:
        cx = pad
        for ch in text:
            d.text((cx, pad), ch, font=f, fill=fill, anchor="la")
            cx += f.getlength(ch) + track
    else:
        d.text((pad, pad), text, font=f, fill=fill, anchor="la")
    if shadow:
        sa = Image.new("L", layer.size, 0)
        sa.paste(layer.getchannel("A"), (off, off))
        sa = sa.filter(ImageFilter.GaussianBlur(blur)).point(lambda v: int(v * salpha))
        sh = Image.new("RGBA", layer.size, (0, 0, 0, 0))
        sh.putalpha(sa)
        layer = Image.alpha_composite(sh, layer)
    base.alpha_composite(layer, (x - pad, y - pad))
    return lh


# ----------------------------------------------------------------------------- shapes

def rr_mask(w: int, h: int, r: int, ss: int = 4) -> Image.Image:
    m = Image.new("L", (w * ss, h * ss), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, w * ss - 1, h * ss - 1], radius=max(r, 0) * ss, fill=255)
    return m.resize((w, h), Image.Resampling.LANCZOS)


def fill_rrect(base: Image.Image, box: tuple[int, int, int, int], r: int, rgb, alpha: float = 1.0,
               shadow: tuple | None = None, outline: tuple | None = None) -> None:
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if shadow:
        blur, dy, sa = shadow
        pad = int(blur * 3 + dy + 4)
        sl = Image.new("L", (w + 2 * pad, h + 2 * pad), 0)
        sl.paste(rr_mask(w, h, r), (pad, pad + dy))
        sl = sl.filter(ImageFilter.GaussianBlur(blur)).point(lambda v: int(v * sa))
        sh = Image.new("RGBA", sl.size, (0, 0, 0, 0))
        sh.putalpha(sl)
        base.alpha_composite(sh, (x0 - pad, y0 - pad))
    m = rr_mask(w, h, r)
    if outline:
        ow, ocol, oalpha = outline
        inner = Image.new("L", (w, h), 0)
        inner.paste(rr_mask(w - 2 * ow, h - 2 * ow, r - ow), (ow, ow))
        ring = ImageChops.subtract(m, inner).point(lambda v: int(v * oalpha))
        layer = Image.new("RGBA", (w, h), ocol + (0,))
        layer.putalpha(ring)
        base.alpha_composite(layer, (x0, y0))
    if rgb is not None:
        fm = m.point(lambda v: int(v * alpha))
        layer = Image.new("RGBA", (w, h), rgb + (0,))
        layer.putalpha(fm)
        base.alpha_composite(layer, (x0, y0))


def arrow(d: ImageDraw.ImageDraw, pts: list[tuple[int, int]], rgba, both: bool = False,
          width: int = 4, head: int = 16) -> None:
    d.line(pts, fill=rgba, width=width, joint="curve")

    def tip(p_from, p_to):
        ang = math.atan2(p_to[1] - p_from[1], p_to[0] - p_from[0])
        a1 = ang + math.radians(150)
        a2 = ang - math.radians(150)
        pts3 = [p_to,
                (p_to[0] + head * math.cos(a1), p_to[1] + head * math.sin(a1)),
                (p_to[0] + head * math.cos(a2), p_to[1] + head * math.sin(a2))]
        d.polygon(pts3, fill=rgba)

    tip(pts[-2], pts[-1])
    if both:
        tip(pts[1], pts[0])


def draw_mark(base: Image.Image, x: int, y: int, size: int, violet) -> None:
    ss = 8
    s = size * ss
    layer = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rounded_rectangle([0, 0, s - 1, s - 1], radius=int(0.25 * s), fill=violet + (255,))
    k = s / 32
    d.polygon([(px * k, py * k) for px, py in MARK_POLY], fill=(255, 255, 255, 255))
    base.alpha_composite(layer.resize((size, size), Image.Resampling.LANCZOS), (x, y))


# ----------------------------------------------------------------------------- card renderers

class Card:
    def __init__(self, cid: str, kind: str, words: int, texts: list[str], panel: tuple | None = None,
                 exempt_banned: tuple[str, ...] = ()):
        self.id = cid
        self.kind = kind
        self.words = words
        self.texts = texts
        self.panel = panel
        self.exempt_banned = exempt_banned
        self.img = Image.new("RGBA", (W, H), (0, 0, 0, 0))


def render_title(t: dict, col: dict, texts: list[str]) -> Card:
    typ = t["type"]
    text = t["text"]
    sub = t.get("sub") or ""
    words = len((text + " " + sub).split())
    card = Card(t["id"], f"title:{typ}", words, [text, sub] if sub else [text])
    base = card.img
    white = (255, 255, 255)
    tint = col["tint"]
    soft = (10, 4, 0.55)
    ink_rgb = col["ink"]

    if typ == "big":
        f_big = font(96, "Semibold")
        y = 150
        for ln in wrap(text, f_big, 1500):
            y += draw_text(base, 120, y, ln, f_big, white + (255,), shadow=soft) + 10
        if sub:
            y += 18
            draw_text(base, 120, y, sub, font(48, "Regular"), tint + (255,), shadow=soft)
    elif typ == "lower":
        f = font(44, "Semibold")
        pw = int(tw(text, f)) + 72
        box = (120, 740, 120 + pw, 740 + 88)
        fill_rrect(base, box, 44, ink_rgb, alpha=0.9)
        draw_text(base, 156, 740 + (88 - line_h(f)) // 2, text, f, white + (255,))
    elif typ == "phase":
        kicker = t["kicker"]
        card.texts.append(kicker)
        card.words += len(kicker.split())
        draw_text(base, 120, 640, kicker, font(26, "Semibold"), col["violet_light"] + (255,), track=7)
        draw_text(base, 120, 684, text, font(64, "Semibold"), white + (255,), shadow=soft)
    elif typ == "mark":
        draw_mark(base, 120, 620, 120, col["violet"])
        wm = font(96, "Semibold")
        draw_text(base, 264, 680 - line_h(wm) // 2, text, wm, white + (255,), shadow=soft)
        if sub:
            draw_text(base, 264, 762, sub, font(36, "Regular"), tint + (255,), shadow=soft)
    else:
        raise ValueError(f"unknown title type {typ} for {t['id']}")
    return card


def render_code(p: dict, col: dict, texts: list[str]) -> Card:
    lines = p["show"]
    caption = p.get("caption")
    path = p["path_chip"]
    words = sum(len(s.split()) for s in lines) + len(path.split()) + (len(caption.split()) if caption else 0)
    all_texts = list(lines) + [path] + ([caption] if caption else [])
    card = Card(p["id"], "proof:code", words, all_texts)
    base = card.img

    X0, X1 = 860, 1856  # 64 px margin on the right
    PAD = 24
    tx = X0 + PAD
    inner_w = (X1 - X0) - 2 * PAD

    # Spec size is 34 px. Shrink only if the longest line would otherwise wrap (never wrap code).
    code_px = 34
    while code_px > 26 and any(tw(ln, font(code_px, "Regular", mono=True)) > inner_w for ln in lines):
        code_px -= 1
    mono = font(code_px, "Regular", mono=True)
    if code_px != 34:
        print(f"note: {p['id']} code set at {code_px} px to avoid wrapping")
    cap_f = font(30, "Regular")
    pill_f = font(30, "Regular", mono=True)
    LH = round(code_px * 1.47)

    for ln in lines:
        if tw(ln, mono) > inner_w:
            print(f"CODE WRAP FAIL: {p['id']} line would wrap ({tw(ln, mono):.0f} > {inner_w}): {ln!r}")
            sys.exit(1)

    extra = (14 + line_h(cap_f) + 4) if caption else 0
    total = 48 + len(lines) * LH + extra + 24
    yc = int(452 - total / 2)
    yc = max(yc, 90)
    if yc + total > CAPTION_TOP - 10:
        print(f"CODE HEIGHT FAIL: {p['id']} bottom {yc + total}")
        sys.exit(1)

    fill_rrect(base, (X0, yc, X1, yc + total), 24, col["ink"], alpha=0.92)

    pw = int(tw(path, pill_f)) + 48
    fill_rrect(base, (tx, yc - 26, tx + pw, yc + 26), 26, col["violet"])
    draw_text(base, tx + 24, yc - 26 + (52 - line_h(pill_f)) // 2, path, pill_f, (255, 255, 255, 255))

    content_top = yc + 48
    for i, ln in enumerate(lines):
        y = content_top + i * LH
        if not ln.strip():
            continue
        cursor = tx
        for seg, role in code_segments(ln):
            colr = {"code": col["paper"], "str": col["mint"], "comment": col["muted"]}[role]
            draw_text(base, cursor, y, seg, mono, colr + (255,))
            cursor += mono.getlength(seg)
    if caption:
        cy = content_top + len(lines) * LH + 14
        draw_text(base, tx, cy, caption, cap_f, col["violet_light"] + (255,))
    card.box = (X0, yc, X1, yc + total)
    return card


STR_RE = re.compile(r"'[^']*'|\"(?:[^\"\\]|\\.)*\"|`[^`]*`")


def code_segments(line: str) -> list[tuple[str, str]]:
    idx = line.find("//")
    code, comment = (line, "") if idx < 0 else (line[:idx], line[idx:])
    segs: list[tuple[str, str]] = []
    pos = 0
    for m in STR_RE.finditer(code):
        if m.start() > pos:
            segs.append((code[pos:m.start()], "code"))
        segs.append((m.group(0), "str"))
        pos = m.end()
    if pos < len(code):
        segs.append((code[pos:], "code"))
    if comment:
        segs.append((comment, "comment"))
    return segs


def render_chips(p: dict, col: dict, texts: list[str]) -> Card:
    items = p["show"]
    path = p["path_chip"]
    words = sum(len(s.split()) for s in items) + len(path.split())
    card = Card(p["id"], "proof:chips", words, list(items) + [path])
    base = card.img
    pill_f = font(30, "Regular", mono=True)
    pw = int(tw(path, pill_f)) + 48
    fill_rrect(base, (120, 150, 120 + pw, 150 + 52), 26, col["violet"])
    draw_text(base, 144, 150 + (52 - line_h(pill_f)) // 2, path, pill_f, (255, 255, 255, 255))

    chip_f = font(32, "Regular", mono=True)
    x, y = 120, 262
    for it in items:
        cw = int(tw(it, chip_f)) + 52
        if x + cw > 1800:
            x = 120
            y += 64 + 18
        fill_rrect(base, (x, y, x + cw, y + 64), 18, col["paper"])
        draw_text(base, x + 26, y + (64 - line_h(chip_f)) // 2, it, chip_f, col["ink"] + (255,))
        x += cw + 18
    return card


def render_quote(p: dict, col: dict, texts: list[str], small: bool) -> Card:
    text = p["show"][0]
    path = p["path_chip"]
    words = len(text.split()) + len(path.split())
    card = Card(p["id"], "proof:quote_small" if small else "proof:quote", words, [text, path])
    base = card.img
    soft = (10, 4, 0.55)
    pill_f = font(30, "Regular", mono=True)
    pw = int(tw(path, pill_f)) + 48
    if small:
        f = font(64, "Semibold")
        top = 672
        draw_text(base, 120, top, text, f, (255, 255, 255, 255), shadow=soft)
        py = top + line_h(f) + 24
        fill_rrect(base, (120, py, 120 + pw, py + 52), 26, col["violet"])
        draw_text(base, 144, py + (52 - line_h(pill_f)) // 2, path, pill_f, (255, 255, 255, 255))
    else:
        f = font(120, "Semibold")
        top = 420 - line_h(f) // 2
        tw_ = int(tw(text, f))
        draw_text(base, 960 - tw_ // 2, top, text, f, (255, 255, 255, 255), shadow=soft)
        py = top + line_h(f) + 36
        fill_rrect(base, (960 - pw // 2, py, 960 + pw // 2, py + 52), 26, col["violet"])
        draw_text(base, 960 - pw // 2 + 24, py + (52 - line_h(pill_f)) // 2, path, pill_f, (255, 255, 255, 255))
    return card


def diagram_texts(plan: dict) -> dict:
    d = plan["overlays"]["diagram"]
    steps = {s["id"]: s for s in d["steps"]}
    a = steps["AD01a"]
    b = steps["AD01b"]
    rows = {n["row"]: n["items"] for n in a["nodes"]}
    row4 = b["adds"][0]["items"]
    side = b["adds"][1]["items"]
    foot = b["footnote"]
    return {"rows": rows, "row4": row4, "side": side, "footnote": foot,
            "arrows_a": a["arrows"], "arrows_b": b["arrows"]}


def render_diagram(step: str, plan: dict, col: dict) -> Card:
    dt = diagram_texts(plan)
    is_b = step == "AD01b"
    texts = [t for items in dt["rows"].values() for t in items]
    if is_b:
        texts += dt["row4"] + dt["side"] + [dt["footnote"]]
    words = sum(len(t.split()) for t in texts)
    card = Card(step, "diagram", words, texts, panel=(160, 80, 1760, 780))
    base = card.img

    fill_rrect(base, (160, 80, 1760, 780), 28, col["paper"], alpha=0.94,
               shadow=(6, 10, 0.30))
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    line_col = col["ink"] + (150,)

    chip_f = font(30, "Semibold")
    node_f = font(32, "Semibold")
    small_f = font(26, "Semibold")

    # row 1: outline chips, muted outline, ink text
    r1 = dt["rows"][1]
    widths = [int(tw(t, chip_f)) + 56 for t in r1]
    total = sum(widths) + 28 * (len(r1) - 1)
    x = 960 - total // 2
    boxes1 = []
    for t, w_ in zip(r1, widths):
        boxes1.append((x, 150, x + w_, 210))
        fill_rrect(base, (x, 150, x + w_, 210), 30, None, outline=(3, col["muted"], 1.0))
        draw_text(base, x + 28, 150 + (60 - line_h(chip_f)) // 2, t, chip_f, col["ink"] + (255,))
        x += w_ + 28

    # row 2: ink box
    t2 = dt["rows"][2][0]
    w2 = int(tw(t2, node_f)) + 80
    b2 = (960 - w2 // 2, 290, 960 + w2 // 2, 354)
    fill_rrect(base, b2, 14, col["ink"])
    draw_text(base, b2[0] + 40, 290 + (64 - line_h(node_f)) // 2, t2, node_f, (255, 255, 255, 255))

    # row 3: violet box, white text
    t3 = dt["rows"][3][0]
    b3 = (260, 430, 1300, 510)
    fill_rrect(base, b3, 14, col["violet"])
    draw_text(base, 260 + (1040 - int(tw(t3, node_f))) // 2, 430 + (80 - line_h(node_f)) // 2, t3, node_f,
              (255, 255, 255, 255))

    # arrows a
    arrow(d, [(960, 210), (960, 290)], line_col)
    arrow(d, [(960, 354), (960, 430)], line_col)

    if is_b:
        # row 4: ink boxes
        x = 200
        boxes4 = []
        for t in dt["row4"]:
            w_ = int(tw(t, small_f)) + 56
            bx = (x, 580, x + w_, 660)
            boxes4.append(bx)
            fill_rrect(base, bx, 14, col["ink"])
            draw_text(base, x + 28, 580 + (80 - line_h(small_f)) // 2, t, small_f, (255, 255, 255, 255))
            x += w_ + 32
        if x - 32 > 1300:
            print(f"DIAGRAM FAIL: row 4 overruns row 3 span ({x - 32})")
            sys.exit(1)
        for bx in boxes4:
            cx = (bx[0] + bx[2]) // 2
            cx = min(max(cx, 270), 1290)
            arrow(d, [(cx, 510), (cx, 580)], line_col)

        # mint outline box, side right, row 4
        side_t = dt["side"][0]
        lines = wrap(side_t, small_f, 300)
        mh = 24 + len(lines) * 36 + 16
        mb = (1340, 580, 1720, 580 + mh)
        fill_rrect(base, mb, 18, None, outline=(4, col["mint"], 1.0))
        for i, ln in enumerate(lines):
            draw_text(base, 1340 + 28, 580 + 24 + i * 36, ln, small_f, col["ink"] + (255,))
        # row 3 <-> model subprocess (elbow)
        arrow(d, [(1300, 470), (1530, 470), (1530, 580)], line_col, both=True)

        # footnote
        foot_f = font(26, "Regular")
        ft = dt["footnote"]
        draw_text(base, 200, 712, ft, foot_f, col["ink"] + (220,))

    base.alpha_composite(layer)
    return card


def render_end_card(plan: dict, col: dict) -> Card:
    el = plan["overlays"]["end_card"]["elements"]

    def grab(pattern: str) -> str:
        for e in el:
            m = re.match(pattern, e)
            if m:
                return m.group(1)
        print(f"END CARD FAIL: no element matches {pattern!r}")
        sys.exit(1)

    wordmark = grab(r"^wordmark: (.+?) \(")
    tagline = grab(r"^line: (.+?) \(violet")
    url = grab(r"^url: (.+?) \(ink")
    credit = grab(r"^credit, 22 px muted: (.+)$")
    texts = [wordmark, tagline, url, credit]
    words = sum(len(t.split()) for t in texts)
    card = Card("EC01", "end_card", words, texts, panel=(210, 130, 1710, 750))
    base = card.img
    fill_rrect(base, (210, 130, 1710, 750), 28, col["paper"], alpha=0.96, shadow=(6, 10, 0.30))

    msize = 170
    wm = font(96, "Semibold")
    gap = 36
    group_w = msize + gap + int(tw(wordmark, wm))
    gx = 960 - group_w // 2
    draw_mark(base, gx, 180, msize, col["violet"])
    draw_text(base, gx + msize + gap, 180 + msize // 2 - line_h(wm) // 2, wordmark, wm, col["ink"] + (255,))

    tf = font(44, "Semibold")
    draw_text(base, 960 - int(tw(tagline, tf)) // 2, 392, tagline, tf, col["violet"] + (255,))

    uf = font(40, "Regular", mono=True)
    draw_text(base, 960 - int(tw(url, uf)) // 2, 500, url, uf, col["ink"] + (255,))

    cf = font(22, "Regular")
    draw_text(base, 960 - int(tw(credit, cf)) // 2, 630, credit, cf, col["muted"] + (255,))
    return card


# ----------------------------------------------------------------------------- checks

def check_geometry(card: Card) -> None:
    alpha = card.img.getchannel("A")
    if card.img.size != (W, H) or card.img.mode != "RGBA":
        raise SystemExit(f"GEOMETRY FAIL {card.id}: size/mode {card.img.size} {card.img.mode}")
    if card.panel:
        x0, y0, x1, y1 = card.panel
        if not (y1 <= CAPTION_TOP and y0 >= MARGIN and x0 >= MARGIN and x1 <= W - MARGIN):
            raise SystemExit(f"PANEL FAIL {card.id}: rect {card.panel} breaks caption zone or margin")
        alpha = alpha.copy()
        alpha.paste(0, (x0, y0, x1, y1))
    bbox = alpha.point(lambda v: 255 if v > 0 else 0).getbbox()
    if bbox is None:
        raise SystemExit(f"GEOMETRY FAIL {card.id}: empty card")
    left, top, right, bottom = bbox
    if left < MARGIN or top < MARGIN or right > W - MARGIN or bottom > CAPTION_TOP:
        raise SystemExit(f"GEOMETRY FAIL {card.id}: ink at {bbox} breaks 64 px margin or y>=840")


def check_text(card: Card, banned: list[str], secrets: list[str]) -> None:
    for t in card.texts:
        low = t.lower()
        for b in banned:
            if b.lower() in low and not (b == "lego" and card.id == "PC03"):
                raise SystemExit(f"BANNED FAIL {card.id}: {b!r} in {t!r}")
        for pat in secrets:
            if re.search(pat, t):
                raise SystemExit(f"SECRET PATTERN FAIL {card.id}: {pat!r} in {t!r}")


def check_word_limits(card: Card) -> None:
    if card.kind.startswith("title") and card.words > 12:
        raise SystemExit(f"WORD LIMIT FAIL {card.id}: {card.words} > 12")
    if card.kind.startswith("proof") and card.words > 45:
        raise SystemExit(f"WORD LIMIT FAIL {card.id}: {card.words} > 45")


# ----------------------------------------------------------------------------- main

def contact_sheet(cards: list[Card], out: Path) -> None:
    cols = 4
    tw_, th = 480, 270
    gap = 24
    label_h = 36
    rows = math.ceil(len(cards) / cols)
    sheet_w = cols * (tw_ + gap) + gap
    sheet_h = rows * (label_h + th + gap) + gap
    sheet = Image.new("RGBA", (sheet_w, sheet_h), (128, 128, 128, 255))
    lf = font(26, "Semibold")
    ink = brand_ink
    for i, c in enumerate(cards):
        r, k = divmod(i, cols)
        x = gap + k * (tw_ + gap)
        y = gap + r * (label_h + th + gap)
        draw_text(sheet, x, y + 4, c.id, lf, ink + (255,))
        bg = Image.new("RGBA", (W, H), (128, 128, 128, 255))
        bg.alpha_composite(c.img)
        sheet.alpha_composite(bg.resize((tw_, th), Image.Resampling.LANCZOS), (x, y + label_h))
    sheet.convert("RGB").save(out, "JPEG", quality=90)


brand_ink: tuple[int, int, int] = (15, 23, 42)


def main() -> int:
    global brand_ink
    plan = load_plan()
    provenance_lint(plan)
    col = brand(plan)
    brand_ink = col["ink"]

    qa = plan["qa"]
    banned = qa["banned_strings"]
    secrets = qa["secret_patterns"]

    PNG_DIR.mkdir(parents=True, exist_ok=True)
    cards: list[Card] = []
    for t in plan["overlays"]["titles"]:
        cards.append(render_title(t, col, []))
    for p in plan["overlays"]["proof_cards"]:
        style = p["style"]
        if style == "code":
            cards.append(render_code(p, col, []))
        elif style == "chips":
            cards.append(render_chips(p, col, []))
        elif style == "quote":
            cards.append(render_quote(p, col, [], small=False))
        elif style == "quote_small":
            cards.append(render_quote(p, col, [], small=True))
        else:
            raise SystemExit(f"unknown proof style {style} for {p['id']}")
    cards.append(render_diagram("AD01a", plan, col))
    cards.append(render_diagram("AD01b", plan, col))
    cards.append(render_end_card(plan, col))

    manifest = []
    for c in cards:
        check_word_limits(c)
        check_text(c, banned, secrets)
        check_geometry(c)
        out = PNG_DIR / f"{c.id}.png"
        c.img.save(out, "PNG")
        manifest.append({"id": c.id, "png": f"cards/png/{c.id}.png", "kind": c.kind, "words": c.words})

    (CARDS / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                         encoding="utf-8")
    contact_sheet(cards, CARDS / "contact_sheet.jpg")
    print(f"rendered {len(cards)} cards: " + ", ".join(c.id for c in cards))
    print(f"wrote {CARDS / 'manifest.json'} and {CARDS / 'contact_sheet.jpg'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
