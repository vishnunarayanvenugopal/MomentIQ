"""MomentIQ explainer v2 - Track B diagram kit (Pillow only; this ffmpeg has no drawtext).

Everything is authored in a 1280x720 *logical* space and rendered at 2x (2560x1440),
then reduced to 1280x720 with Lanczos. Minimum text size is 26 logical px.
"""
from __future__ import annotations

import math
import subprocess
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

W, H = 1280, 720
S = 2  # supersample factor
MIN_TEXT = 26

# --- look (copied from the plan, section 4.5) -----------------------------
BG = (5, 7, 13)
NAVY = (10, 18, 38)
CYAN = (79, 216, 255)
AMBER = (255, 198, 90)
VIOLET = (167, 139, 250)
MINT = (94, 234, 212)
CORAL = (255, 122, 144)
WHITE = (245, 247, 252)
DIM = (160, 172, 196)

SANS = "/System/Library/Fonts/SFNS.ttf"
MONO = "/System/Library/Fonts/SFNSMono.ttf"
SANS_FALLBACK = "/System/Library/Fonts/HelveticaNeue.ttc"
MONO_FALLBACK = "/System/Library/Fonts/Menlo.ttc"

_FONT_CACHE: dict = {}
TEXT_LOG: list = []  # (string, logical_size) for every text drawn - used by the B-5 audit


def font(size: float, weight: str = "Regular", mono: bool = False) -> ImageFont.FreeTypeFont:
    key = (round(size * S), weight, mono)
    f = _FONT_CACHE.get(key)
    if f is None:
        path = MONO if mono else SANS
        try:
            f = ImageFont.truetype(path, int(round(size * S)))
            if mono:
                if weight in ("Bold", "Semibold", "Heavy"):
                    f.set_variation_by_name("Bold")
                else:
                    f.set_variation_by_name("Regular")
            else:
                f.set_variation_by_name(weight)
        except Exception:
            f = ImageFont.truetype(MONO_FALLBACK if mono else SANS_FALLBACK, int(round(size * S)))
        _FONT_CACHE[key] = f
    return f


def px(v: float) -> int:
    return int(round(v * S))


def ease(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def rgba(c, a=255):
    return (c[0], c[1], c[2], int(a))


def mix(c1, c2, k):
    return tuple(int(round(c1[i] + (c2[i] - c1[i]) * k)) for i in range(3))


def text_w(txt: str, size: float, weight="Regular", mono=False) -> float:
    return font(size, weight, mono).getlength(txt) / S


def draw_text(d: ImageDraw.ImageDraw, xy, txt, size, color=WHITE, weight="Regular", mono=False,
              anchor="la", alpha=255, log=True):
    if size < MIN_TEXT - 1e-6:
        raise ValueError(f"text '{txt}' at {size}px is under the {MIN_TEXT}px floor")
    if log:
        TEXT_LOG.append((txt, size))
    d.text((px(xy[0]), px(xy[1])), txt, font=font(size, weight, mono), fill=rgba(color, alpha), anchor=anchor)


def background() -> Image.Image:
    """#05070D with a navy corner glow and a faint dot grid (2x)."""
    im = Image.new("RGB", (W * S, H * S), BG)
    glow = Image.new("RGB", (W * S, H * S), BG)
    gd = ImageDraw.Draw(glow)
    gd.ellipse((px(-300), px(-260), px(900), px(520)), fill=NAVY)
    glow = glow.filter(ImageFilter.GaussianBlur(px(150)))
    im = Image.blend(im, glow, 0.9)
    d = ImageDraw.Draw(im)
    for gx in range(40, W, 40):
        for gy in range(40, H, 40):
            d.ellipse((px(gx) - 1, px(gy) - 1, px(gx) + 1, px(gy) + 1), fill=(22, 30, 52))
    return im


# --------------------------------------------------------------------------
# icons (vector, drawn into an ImageDraw at logical coordinates)
# --------------------------------------------------------------------------
def icon_lock(d, cx, cy, s, color, alpha=255):
    c = rgba(color, alpha)
    w, h = s * 0.9, s * 0.65
    d.rounded_rectangle((px(cx - w / 2), px(cy - h / 4), px(cx + w / 2), px(cy - h / 4 + h)), radius=px(s * 0.1), fill=c)
    r = s * 0.28
    d.arc((px(cx - r), px(cy - h / 4 - r * 1.5), px(cx + r), px(cy - h / 4 + r * 0.5)), 180, 360, fill=c, width=px(s * 0.1))
    d.line((px(cx - r), px(cy - h / 4 - r * 0.5), px(cx - r), px(cy - h / 4)), fill=c, width=px(s * 0.1))
    d.line((px(cx + r), px(cy - h / 4 - r * 0.5), px(cx + r), px(cy - h / 4)), fill=c, width=px(s * 0.1))
    d.ellipse((px(cx - s * 0.07), px(cy + h * 0.1), px(cx + s * 0.07), px(cy + h * 0.1 + s * 0.14)), fill=BG)


def icon_cloud(d, cx, cy, s, color, alpha=255):
    m = Image.new("L", (px(2 * s), px(2 * s)), 0)
    md = ImageDraw.Draw(m)
    ox, oy = s, s
    for dx, dy, r in ((-0.28, 0.05, 0.26), (0.0, -0.1, 0.34), (0.3, 0.06, 0.24)):
        md.ellipse((px(ox + dx * s - r * s), px(oy + dy * s - r * s), px(ox + dx * s + r * s), px(oy + dy * s + r * s)), fill=int(alpha))
    md.rectangle((px(ox - 0.28 * s), px(oy + 0.05 * s), px(ox + 0.3 * s), px(oy + 0.3 * s)), fill=int(alpha))
    d._image.paste(tuple(color), (px(cx - s), px(cy - s)), m)


def icon_chip(d, cx, cy, s, color, alpha=255):
    c = rgba(color, alpha)
    r = s * 0.32
    d.rounded_rectangle((px(cx - r), px(cy - r), px(cx + r), px(cy + r)), radius=px(s * 0.06), outline=c, width=px(s * 0.07))
    for k in (-0.18, 0.0, 0.18):
        d.line((px(cx + k * s), px(cy - r), px(cx + k * s), px(cy - r - s * 0.12)), fill=c, width=px(s * 0.05))
        d.line((px(cx + k * s), px(cy + r), px(cx + k * s), px(cy + r + s * 0.12)), fill=c, width=px(s * 0.05))
        d.line((px(cx - r), px(cy + k * s), px(cx - r - s * 0.12), px(cy + k * s)), fill=c, width=px(s * 0.05))
        d.line((px(cx + r), px(cy + k * s), px(cx + r + s * 0.12), px(cy + k * s)), fill=c, width=px(s * 0.05))
    d.rectangle((px(cx - r * 0.45), px(cy - r * 0.45), px(cx + r * 0.45), px(cy + r * 0.45)), fill=c)


def icon_check(d, cx, cy, s, color, alpha=255):
    c = rgba(color, alpha)
    d.line([(px(cx - s * 0.3), px(cy)), (px(cx - s * 0.08), px(cy + s * 0.22)), (px(cx + s * 0.32), px(cy - s * 0.24))], fill=c, width=px(s * 0.12), joint="curve")


ICONS = {"lock": icon_lock, "cloud": icon_cloud, "chip": icon_chip, "check": icon_check}


# --------------------------------------------------------------------------
# node cards
# --------------------------------------------------------------------------
def _card(w, h, lines, accent, lit: float, icon=None, radius=18, pad=14):
    """Return an RGBA sprite (2x) for a glass card. `lit` in [0,1] tints it with the accent."""
    sp = Image.new("RGBA", (px(w), px(h)), (0, 0, 0, 0))
    d = ImageDraw.Draw(sp)
    fill_a = int(18 + lit * 40)
    base = mix(WHITE, accent, lit * 0.85)
    d.rounded_rectangle((0, 0, px(w) - 1, px(h) - 1), radius=px(radius), fill=rgba(base, fill_a))
    edge_a = int(140 + lit * 115)
    d.rounded_rectangle((0, 0, px(w) - 1, px(h) - 1), radius=px(radius), outline=rgba(accent, edge_a), width=px(2))
    # text block, vertically centred
    sizes = [(l[1] * 1.22) for l in lines]
    total = sum(sizes)
    y = (h - total) / 2
    for (txt, size, weight, color, mono), sz in zip(lines, sizes):
        draw_text(d, (w / 2, y + sz / 2), txt, size, mix(color, WHITE, lit * (0.65 if color == DIM else 0.3)), weight, mono, anchor="mm")
        y += sz
    if icon:
        ICONS[icon](d, w - 30, 30, 34, accent)
    return sp


def L(txt, size=28, weight="Semibold", color=WHITE, mono=False):
    return (txt, size, weight, color, mono)


class Node:
    def __init__(self, nid, x, y, w, h, lines, accent, appear, lit_at=None, lit_end=None, icon=None, glow_pulse=None):
        self.id, self.x, self.y, self.w, self.h = nid, x, y, w, h
        self.lines, self.accent, self.appear = lines, accent, appear
        self.lit_at, self.lit_end, self.icon = lit_at, lit_end, icon
        self.glow_pulse = glow_pulse or []  # list of (t0, t1) glow flashes
        self.s0 = _card(w, h, lines, accent, 0.0, icon)
        self.s1 = _card(w, h, lines, accent, 1.0, icon)
        g = Image.new("RGBA", (px(w + 80), px(h + 80)), (0, 0, 0, 0))
        gd = ImageDraw.Draw(g)
        gd.rounded_rectangle((px(40), px(40), px(w + 40), px(h + 40)), radius=px(20), fill=rgba(accent, 200))
        self.glow = g.filter(ImageFilter.GaussianBlur(px(18)))

    def side(self, which):
        return {"r": (self.x + self.w, self.y + self.h / 2), "l": (self.x, self.y + self.h / 2),
                "t": (self.x + self.w / 2, self.y), "b": (self.x + self.w / 2, self.y + self.h)}[which]

    def lit_amount(self, t):
        if self.lit_at is None:
            return 0.0
        a = ease((t - self.lit_at) / 0.35)
        if self.lit_end is not None:
            a *= 1.0 - ease((t - self.lit_end) / 0.35)
        return a


class Edge:
    def __init__(self, pts, appear, dur, accent, packets, label=None, label_at=0.5, dashed=False, width=3):
        self.pts, self.appear, self.dur, self.accent = pts, appear, dur, accent
        self.packets, self.label, self.label_at, self.dashed, self.width = packets, label, label_at, dashed, width
        self.seg = [math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
        self.length = sum(self.seg)

    def point_at(self, dist):
        dist = max(0.0, min(self.length, dist))
        for i, sl in enumerate(self.seg):
            if dist <= sl or i == len(self.seg) - 1:
                k = 0 if sl == 0 else dist / sl
                a, b = self.pts[i], self.pts[i + 1]
                return (a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k)
            dist -= sl
        return self.pts[-1]

    def partial(self, frac):
        target = self.length * frac
        out = [self.pts[0]]
        for i, sl in enumerate(self.seg):
            if target >= sl:
                out.append(self.pts[i + 1])
                target -= sl
            else:
                k = 0 if sl == 0 else target / sl
                a, b = self.pts[i], self.pts[i + 1]
                out.append((a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k))
                break
        return out


def _dot_sprite(color, r=11):
    n = px(r * 4)
    sp = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(sp)
    d.ellipse((n / 2 - px(r), n / 2 - px(r), n / 2 + px(r), n / 2 + px(r)), fill=rgba(color, 255))
    glow = sp.filter(ImageFilter.GaussianBlur(px(r * 0.9)))
    glow = Image.alpha_composite(glow, glow)
    d2 = ImageDraw.Draw(glow)
    d2.ellipse((n / 2 - px(r * 0.55), n / 2 - px(r * 0.55), n / 2 + px(r * 0.55), n / 2 + px(r * 0.55)), fill=rgba(WHITE, 255))
    return glow


class Diagram:
    def __init__(self, did, title, dur, accent=CYAN, subtitle=None):
        self.id, self.title, self.dur, self.accent, self.subtitle = did, title, dur, accent, subtitle
        self.nodes: dict[str, Node] = {}
        self.edges: list[Edge] = []
        self.extras = []  # callables fn(canvas, draw, t)
        self._bg = None
        self._dots = {}

    # -- authoring ---------------------------------------------------------
    def node(self, nid, x, y, w, h, lines, accent=CYAN, appear=0.0, lit_at=None, lit_end=None, icon=None):
        self.nodes[nid] = Node(nid, x, y, w, h, lines, accent, appear, lit_at, lit_end, icon)
        return self.nodes[nid]

    def edge(self, a, b, appear, sa="r", sb="l", via=None, accent=None, packets=(), label=None, label_at=0.5,
             dashed=False, dur=0.35, width=3, pts=None):
        if pts is None:
            pa = self.nodes[a].side(sa)
            pb = self.nodes[b].side(sb)
            pts = [pa] + list(via or []) + [pb]
        e = Edge(pts, appear, dur, accent or self.nodes[a].accent, list(packets), label, label_at, dashed, width)
        self.edges.append(e)
        return e

    def extra(self, fn):
        self.extras.append(fn)

    # -- rendering ---------------------------------------------------------
    def _static(self):
        if self._bg is None:
            bg = background()
            d = ImageDraw.Draw(bg)
            draw_text(d, (40, 70), self.title, 30, WHITE, "Bold", anchor="lm")
            if self.subtitle:
                draw_text(d, (40 + text_w(self.title, 30, "Bold") + 18, 71), self.subtitle, 26, DIM, "Regular", anchor="lm")
            self._bg = bg
        return self._bg

    def frame(self, t: float) -> Image.Image:
        cv = self._static().copy()
        d = ImageDraw.Draw(cv, "RGBA")
        # edges (draw-on) under the nodes
        for e in self.edges:
            p = ease((t - e.appear) / e.dur)
            if p <= 0:
                continue
            pts = e.partial(p)
            col = rgba(e.accent, 200)
            pp = [(px(x), px(y)) for x, y in pts]
            if e.dashed:
                self._dashed(d, pp, col, px(e.width))
            else:
                d.line(pp, fill=col, width=px(e.width), joint="curve")
            if p >= 0.999:
                self._arrow(d, e.pts[-2], e.pts[-1], e.accent)
        # nodes
        for n in self.nodes.values():
            a = ease((t - n.appear) / 0.35)
            if a <= 0.999:
                # ghost skeleton: the structure is faintly visible before each node lights up
                gh = n.s0.copy()
                gh.putalpha(gh.getchannel("A").point(lambda v: int(v * 0.3)))
                cv.paste(gh, (px(n.x), px(n.y)), gh)
            if a <= 0:
                continue
            lit = n.lit_amount(t)
            if lit > 0.01:
                gl = n.glow.copy()
                gl.putalpha(gl.getchannel("A").point(lambda v, k=lit * a * 0.55: int(v * k)))
                cv.paste(gl, (px(n.x - 40), px(n.y - 40)), gl)
            sp = n.s0 if lit < 0.02 else Image.blend(n.s0, n.s1, lit)
            if a < 0.999:
                sp = sp.copy()
                sp.putalpha(sp.getchannel("A").point(lambda v, k=a: int(v * k)))
                dy = (1 - a) * 14
            else:
                dy = 0
            cv.paste(sp, (px(n.x), px(n.y + dy)), sp)
        d = ImageDraw.Draw(cv, "RGBA")
        # packets + edge labels
        for e in self.edges:
            for (t0, t1) in e.packets:
                if t0 <= t <= t1:
                    k = ease((t - t0) / (t1 - t0)) if False else (t - t0) / (t1 - t0)
                    x, y = e.point_at(e.length * k)
                    sp = self._dot(e.accent)
                    cv.paste(sp, (px(x) - sp.width // 2, px(y) - sp.height // 2), sp)
            if e.label and t >= e.appear + e.dur:
                x, y = e.point_at(e.length * e.label_at)
                tw = text_w(e.label, 26, "Semibold", e.label.startswith("-") and False)
                d.rounded_rectangle((px(x - tw / 2 - 10), px(y - 20), px(x + tw / 2 + 10), px(y + 20)), radius=px(12), fill=rgba(BG, 235), outline=rgba(e.accent, 200), width=px(2))
                draw_text(d, (x, y), e.label, 26, e.accent, "Semibold", anchor="mm")
        for fn in self.extras:
            fn(cv, ImageDraw.Draw(cv, "RGBA"), t)
        return cv.resize((W, H), Image.LANCZOS)

    def _dot(self, color):
        if color not in self._dots:
            self._dots[color] = _dot_sprite(color)
        return self._dots[color]

    @staticmethod
    def _arrow(d, a, b, accent):
        ang = math.atan2(b[1] - a[1], b[0] - a[0])
        L_, Wd = 15, 9
        tip = (b[0], b[1])
        p1 = (tip[0] - L_ * math.cos(ang) + Wd * math.sin(ang), tip[1] - L_ * math.sin(ang) - Wd * math.cos(ang))
        p2 = (tip[0] - L_ * math.cos(ang) - Wd * math.sin(ang), tip[1] - L_ * math.sin(ang) + Wd * math.cos(ang))
        d.polygon([(px(tip[0]), px(tip[1])), (px(p1[0]), px(p1[1])), (px(p2[0]), px(p2[1]))], fill=rgba(accent, 235))

    @staticmethod
    def _dashed(d, pp, col, width, dash=26, gap=16):
        for i in range(len(pp) - 1):
            (x0, y0), (x1, y1) = pp[i], pp[i + 1]
            ln = math.dist((x0, y0), (x1, y1))
            if ln == 0:
                continue
            pos = 0.0
            while pos < ln:
                e_ = min(ln, pos + dash)
                d.line((x0 + (x1 - x0) * pos / ln, y0 + (y1 - y0) * pos / ln, x0 + (x1 - x0) * e_ / ln, y0 + (y1 - y0) * e_ / ln), fill=col, width=width)
                pos += dash + gap

    def render(self, out_path: Path, fps=30, nframes=None):
        nframes = nframes or int(round(self.dur * fps))
        w = FrameWriter(out_path, fps)
        for i in range(nframes):
            w.write(self.frame(i / fps))
        w.close()
        return nframes


class FrameWriter:
    """Pipe raw RGB frames to ffmpeg (libx264, yuv420p, no audio)."""

    def __init__(self, out_path: Path, fps=30, w=W, h=H, crf=14):
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.p = subprocess.Popen(
            ["nice", "-n", "10", "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
             "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
             "-pix_fmt", "yuv420p", "-r", str(fps), "-movflags", "+faststart", str(out_path)],
            stdin=subprocess.PIPE)
        self.size = (w, h)

    def write(self, im: Image.Image):
        if im.size != self.size:
            im = im.resize(self.size, Image.LANCZOS)
        self.p.stdin.write(im.convert("RGB").tobytes())

    def close(self):
        self.p.stdin.close()
        rc = self.p.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited {rc}")


def pill(d, x, y, txt, size=26, accent=CYAN, weight="Semibold", mono=False, pad=14, alpha=255, fill_a=40):
    """Rounded label with accent outline. Returns its width."""
    tw = text_w(txt, size, weight, mono)
    h = size * 1.55
    d.rounded_rectangle((px(x), px(y), px(x + tw + pad * 2), px(y + h)), radius=px(h / 2), fill=rgba(accent, fill_a), outline=rgba(accent, int(alpha * 0.85)), width=px(2))
    draw_text(d, (x + pad, y + h / 2), txt, size, accent if accent != BG else WHITE, weight, mono, anchor="lm", alpha=alpha)
    return tw + pad * 2
