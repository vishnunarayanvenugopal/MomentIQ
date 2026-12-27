"""Helpers shared by build_real.py and build_screens.py (Pillow overlays on piped ffmpeg frames)."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

from diagram_kit import (AMBER, BG, CORAL, CYAN, DIM, MINT, VIOLET, WHITE, FrameWriter, H, S, W, draw_text, ease, mix, px, rgba,
                         text_w, pill)
from manifest_util import FILM, REPO, WORK

PLAN_JSON = FILM / "04_plan/plan_v090_full_6ch_film_1_1x_16x9.json"
GRAPH_TXT = FILM / "06_render/plan_v090_full_6ch_film_1_1x_16x9_filter_graph.txt"
GROUNDING = FILM / "07_verify/v090_full_film_visual_grounding.json"
LUTS = REPO / "assets/luts"


def new_overlay():
    ov = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
    return ov, ImageDraw.Draw(ov)


def finish(frame: Image.Image, ov: Image.Image) -> Image.Image:
    small = ov.resize((W, H), Image.LANCZOS)
    out = frame.convert("RGB").copy()
    out.paste(small, (0, 0), small)
    return out


def scrim(d, x0, y0, x1, y1, alpha=150, radius=16, outline=None):
    d.rounded_rectangle((px(x0), px(y0), px(x1), px(y1)), radius=px(radius), fill=(5, 7, 13, alpha),
                        outline=rgba(outline, 200) if outline else None, width=px(2))


def ff_frames(inputs: list[str], filter_complex: str | None = None, vf: str | None = None, out_label: str = "[v]",
              w: int = W, h: int = H, extra: list[str] | None = None):
    """Yield PIL RGB frames decoded by ffmpeg (rawvideo pipe)."""
    cmd = ["nice", "-n", "10", "ffmpeg", "-loglevel", "error", "-nostdin"] + inputs
    if filter_complex:
        cmd += ["-filter_complex", filter_complex, "-map", out_label]
    elif vf:
        cmd += ["-vf", vf]
    cmd += (extra or []) + ["-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = w * h * 3
    try:
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size:
                break
            yield Image.frombytes("RGB", (w, h), buf)
    finally:
        p.terminate()
        p.stdout.close()
        p.wait()


def write_clip(out_path: Path, frames, n: int, fps=30):
    """Encode `n` frames from an iterable of PIL images (holds the last frame if the source runs short)."""
    wr = FrameWriter(out_path, fps)
    last = None
    count = 0
    for fr in frames:
        wr.write(fr)
        last = fr
        count += 1
        if count >= n:
            break
    while count < n and last is not None:
        wr.write(last)
        count += 1
    wr.close()
    return count


# ---- real grade chains (parsed from the v0.9.0 filter graph) ---------------------------------------------------
_CHAINS: dict[int, str] | None = None


def grade_chains() -> dict[int, str]:
    global _CHAINS
    if _CHAINS is not None:
        return _CHAINS
    chains: dict[int, str] = {}
    base = 0
    for line in GRAPH_TXT.read_text().splitlines():
        m = re.match(r"# --- CHUNK \d+ \[(\d+)\.\.(\d+)\)", line)
        if m:
            base = int(m.group(1))
            continue
        m = re.match(r"\[(\d+):v\](.*?)\[v\d+\];\s*$", line)
        if not m:
            continue
        idx = base + int(m.group(1))
        mm = re.search(r"crop=1920:1080,setsar=1,fps=[\d.]+,(.*?),?format=yuv420p,setpts", m.group(2))
        chains[idx] = mm.group(1).rstrip(",") if mm else ""
    _CHAINS = chains
    return chains


_PLAN = None


def plan():
    global _PLAN
    if _PLAN is None:
        _PLAN = json.loads(PLAN_JSON.read_text())
    return _PLAN


def seg_info(seg_id: str) -> tuple[int, dict]:
    for i, c in enumerate(plan()["clips"]):
        if c["segment_id"] == seg_id:
            return i, c
    raise KeyError(seg_id)


def seg_source(seg_id: str) -> Path:
    return REPO / seg_info(seg_id)[1]["source_path"]


def seg_chain(seg_id: str) -> str:
    return grade_chains().get(seg_info(seg_id)[0], "")


def fit_16x9(w=W, h=H) -> str:
    return f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h},setsar=1,fps=30"


def grounding_beat(seg_id: str) -> dict:
    g = json.loads(GROUNDING.read_text())
    for b in g["beats"]:
        if b["segment_id"] == seg_id:
            return b
    raise KeyError(seg_id)


def wrap_text(txt: str, size: float, max_w: float, weight="Regular", mono=False) -> list[str]:
    words, lines, cur = txt.split(" "), [], ""
    for w_ in words:
        t = (cur + " " + w_).strip()
        if text_w(t, size, weight, mono) <= max_w:
            cur = t
        else:
            if cur:
                lines.append(cur)
            cur = w_
    if cur:
        lines.append(cur)
    return lines


def run_imu_cmd(lrv: Path, out_cmd: Path, start: float, dur: float, sign: float, axis: str, step: float) -> dict:
    """Run the Track-B helper in a subprocess with the repo's src on PYTHONPATH (the single guarded vidx import)."""
    import os
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(REPO / "src"))
    helper = Path(__file__).parent / "imu_cmd.py"
    r = subprocess.run([str(REPO / ".venv/bin/python"), str(helper), str(lrv), str(out_cmd), str(start), str(dur), str(sign), axis, str(step)],
                       capture_output=True, text=True, env=env, cwd="/tmp")
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-500:])
    return json.loads(r.stdout.strip().splitlines()[-1])
