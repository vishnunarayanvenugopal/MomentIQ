"""v0.9.1 orientation audit: zero "spin your head to watch it" clips.

Two layers, because the failure that reached viewers in v0.9.0 was invisible to container metadata (every source probed as
upright 1920x1080 with no rotation tag, yet the *pixels* of a 360-reframe window were turned 90 degrees):

1. ``probe_orientation_metadata`` - ``ffprobe`` ``width`` / ``height`` / ``side_data_list`` (displaymatrix ``rotation``) /
   ``tags.rotate``: flags portrait frames and non-zero container rotation.
2. ``estimate_frame_orientation`` - a *visual* check on decoded frames:
   * quarter turn (0/90/180/270): where the sky sits (the top band is bright/blue/smooth in an upright landscape);
   * horizon tilt: the dominant axis-aligned edge direction (structure-tensor vote on 4x the gradient angle);
   * ``vlm_upright_rotations`` - the local Qwen3-VL-4B picks the upright panel of a 4-rotation montage, twice with the panels shuffled
     (covers sky-less / night scenes; a rotation is only *confirmed* when both passes agree).

``audit_plan_orientation`` samples every clip window of an ``EditPlan`` and returns suspects plus the exact ``rotate_deg`` that
would fix a quarter-turn (``0``-> nothing, ``90`` = clockwise ``transpose=1``, ``180`` = ``hflip,vflip``, ``270`` = ``transpose=2``).
``contact_sheet`` renders labelled thumbnails of suspects so a human can confirm before anything is changed.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Iterable, Optional

import cv2
import numpy as np

QUARTER_FLAG_MIN_CONF = 0.55
TILT_FLAG_DEG = 12.0
TILT_FLAG_MIN_CONF = 0.30


# ----------------------------------------------------------------------------------------------------------------------
# 1. container metadata
# ----------------------------------------------------------------------------------------------------------------------
def probe_orientation_metadata(path: Path) -> dict[str, Any]:
    """`{width, height, rotation_deg, tags_rotate, portrait, rotated_metadata, ok}` for the first video stream."""
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", str(path)], capture_output=True, text=True
    )
    try:
        st = json.loads(res.stdout)["streams"][0]
    except (ValueError, KeyError, IndexError):
        return {"ok": False, "reason": "ffprobe failed"}
    rot_side: Optional[float] = None
    for sd in st.get("side_data_list", []) or []:
        if "rotation" in sd:
            try:
                rot_side = float(sd["rotation"])
            except (TypeError, ValueError):
                pass
    tag: Optional[float] = None
    try:
        t = (st.get("tags") or {}).get("rotate")
        tag = float(t) if t is not None else None
    except (TypeError, ValueError):
        tag = None
    w, h = int(st.get("width", 0) or 0), int(st.get("height", 0) or 0)
    eff = rot_side if rot_side is not None else (tag or 0.0)
    return {
        "ok": True, "width": w, "height": h, "rotation_deg": rot_side, "tags_rotate": tag,
        "portrait": h > w, "rotated_metadata": int(round(abs(eff))) % 360 != 0,
    }


# ----------------------------------------------------------------------------------------------------------------------
# 2. visual orientation
# ----------------------------------------------------------------------------------------------------------------------
def _rot(img: np.ndarray, deg: int) -> np.ndarray:
    """Rotate a frame clockwise by a quarter-turn multiple (same sense as ffmpeg ``transpose=1`` for 90)."""
    return {0: img, 90: cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), 180: cv2.rotate(img, cv2.ROTATE_180), 270: cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)}[deg]


def sky_band_scores(frame_bgr: np.ndarray) -> dict[str, float]:
    """Fraction of each outer band (top/bottom/left/right, 22 %) that looks like open sky: bright, low-texture and not warm."""
    small = cv2.resize(frame_bgr, (320, 180), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    grad = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    b, g, r = (small[..., k].astype(np.int16) for k in range(3))
    sky = (hsv[..., 2] > 150) & (grad < 40.0) & (b >= r - 4) & (hsv[..., 1] < 170)
    h, w = sky.shape
    bh, bw = int(h * 0.22), int(w * 0.22)
    return {
        "top": float(sky[:bh].mean()), "bottom": float(sky[-bh:].mean()),
        "left": float(sky[:, :bw].mean()), "right": float(sky[:, -bw:].mean()),
    }


def horizon_tilt(frame_bgr: np.ndarray) -> tuple[float, float]:
    """`(tilt_deg in [-45, 45), confidence 0..1)`: deviation of the dominant axis-aligned edge direction from the image axes."""
    small = cv2.resize(frame_bgr, (480, 270), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    thr = float(np.percentile(mag, 92.0))
    m = mag > max(thr, 1e-3)
    if int(m.sum()) < 200:
        return 0.0, 0.0
    th = np.arctan2(gy[m], gx[m])
    wgt = mag[m]
    z = np.sum(wgt * np.exp(4j * th)) / float(np.sum(wgt))
    return float(np.degrees(np.angle(z)) / 4.0), float(np.abs(z))


def estimate_frame_orientation(frame_bgr: np.ndarray) -> dict[str, Any]:
    """Heuristic orientation verdict for one decoded frame (sky position + horizon tilt).

    `quarter_fix` is the clockwise rotation (0/90/180/270) that makes the frame upright, `quarter_conf` how sure we are.
    Scenes with no visible sky are never flagged here (the VLM pass, `vlm_upright_rotations`, covers those)."""
    sky = sky_band_scores(frame_bgr)
    tilt, tconf = horizon_tilt(frame_bgr)
    fix, conf, why = 0, 0.0, "upright_or_unknown"
    top = sky["top"]
    # a sky band that is far brighter/smoother than the top band says "up" is somewhere else
    cand = {"bottom": 180, "left": 90, "right": 270}
    side = max(cand, key=lambda k: sky[k])
    if sky[side] >= 0.50 and sky[side] >= top + 0.40:
        fix, conf, why = cand[side], min(1.0, 0.45 + sky[side] - top), f"sky:{side}={sky[side]:.2f} top={top:.2f}"
    return {
        "quarter_fix": fix, "quarter_conf": round(float(conf), 3), "why": why,
        "sky": {k: round(v, 3) for k, v in sky.items()}, "tilt_deg": round(tilt, 2), "tilt_conf": round(tconf, 3),
    }


_VLM_MONTAGE_PROMPT = (
    "The image shows four panels (1, 2, 3, 4): the SAME photo from a travel video, each turned by a different multiple of 90 degrees. "
    "Exactly one panel is the correct way up (sky / ceiling at the top, ground at the bottom, people standing upright). "
    'Which panel is correctly oriented? Reply ONLY with JSON: {"upright": 1 | 2 | 3 | 4}'
)
# two passes with the panel order shuffled so a position bias can never produce a verdict on its own
_MONTAGE_ORDERS = ((0, 90, 180, 270), (180, 270, 0, 90))


def _montage(frame_bgr: np.ndarray, order: tuple[int, ...]) -> np.ndarray:
    cell_w = cell_h = 400
    tiles = []
    base = cv2.resize(frame_bgr, (640, 360), interpolation=cv2.INTER_AREA)
    for k, deg in enumerate(order):
        r = _rot(base, deg)
        h, w = r.shape[:2]
        sc = min(cell_w / w, cell_h / h)
        r = cv2.resize(r, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
        t = np.zeros((cell_h, cell_w, 3), np.uint8)
        y0, x0 = (cell_h - r.shape[0]) // 2, (cell_w - r.shape[1]) // 2
        t[y0 : y0 + r.shape[0], x0 : x0 + r.shape[1]] = r
        cv2.rectangle(t, (0, 0), (46, 46), (0, 0, 0), -1)
        cv2.putText(t, str(k + 1), (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        tiles.append(t)
    return np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])


def combine_montage_votes(votes: tuple[Optional[int], ...]) -> tuple[int, str]:
    """`(fix_rotate_deg, status)`: `confirmed` = every pass chose the same non-zero rotation; `uncertain` = passes disagree and
    at least one wanted a rotation (goes to human review); `upright` otherwise."""
    nz = [v for v in votes if v]
    if nz and len(nz) == len(votes) and len(set(nz)) == 1:
        return int(nz[0]), "confirmed"
    if nz:
        return 0, "uncertain"
    return 0, "upright"


def vlm_upright_rotations(frames_bgr: list[np.ndarray]) -> list[tuple[int, str, list[Optional[int]]]]:
    """Per frame `(fix_rotate_deg, status, raw_votes)` from the local Qwen3-VL-4B four-panel "which one is upright?" probe.

    A single yes/no "is this upside-down?" answer from a 4-bit 4B model over-flags night scenes; the comparative montage asked in two
    shuffled orders only *confirms* a rotation when both passes agree.  Fail-soft: any model failure yields `(0, "unavailable", [])`."""
    import re
    import tempfile

    try:
        from mlx_vlm import generate, load  # type: ignore[import-not-found]
        from mlx_vlm.prompt_utils import apply_chat_template  # type: ignore[import-not-found]
        from mlx_vlm.utils import load_config  # type: ignore[import-not-found]

        from vidx.m09_judge.visual_grounding import DEFAULT_VLM_REPO
    except Exception:  # noqa: BLE001
        return [(0, "unavailable", [])] * len(frames_bgr)
    out: list[tuple[int, str, list[Optional[int]]]] = []
    model, proc = load(DEFAULT_VLM_REPO)
    cfg = load_config(DEFAULT_VLM_REPO)
    with tempfile.TemporaryDirectory(prefix="vidx_orient_") as td:
        jpg = Path(td) / "m.jpg"
        for fr in frames_bgr:
            votes: list[Optional[int]] = []
            for order in _MONTAGE_ORDERS:
                cv2.imwrite(str(jpg), _montage(fr, order))
                try:
                    res = generate(model, proc, apply_chat_template(proc, cfg, _VLM_MONTAGE_PROMPT, num_images=1), [str(jpg)], max_tokens=20, temp=0.0, verbose=False)
                    m = re.search(r'"upright"\s*:\s*([1-4])', res.text if hasattr(res, "text") else str(res))
                    votes.append(order[int(m.group(1)) - 1] if m else None)
                except Exception:  # noqa: BLE001
                    votes.append(None)
            if all(v is None for v in votes):
                out.append((0, "unavailable", votes))
            else:
                fix, status = combine_montage_votes(tuple(votes))
                out.append((fix, status, votes))
    return out


def _read_frame(cap: cv2.VideoCapture, t: float) -> Optional[np.ndarray]:
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(t * fps)))
    ok, frame = cap.read()
    return frame if ok and frame is not None and frame.size else None


def audit_window(path: Path, in_sec: float, out_sec: float, *, samples: int = 3) -> dict[str, Any]:
    """Sample `samples` frames across `[in_sec, out_sec)` and aggregate: quarter turn = majority vote of confident frames,
    tilt = median over confident frames."""
    cap = cv2.VideoCapture(str(path))
    votes: list[tuple[int, float]] = []
    tilts: list[tuple[float, float]] = []
    n_ok = 0
    for k in range(samples):
        t = in_sec + (out_sec - in_sec) * (0.15 + 0.7 * k / max(1, samples - 1))
        fr = _read_frame(cap, t)
        if fr is None:
            continue
        n_ok += 1
        est = estimate_frame_orientation(fr)
        votes.append((est["quarter_fix"], est["quarter_conf"]))
        tilts.append((est["tilt_deg"], est["tilt_conf"]))
    cap.release()
    fixes = [f for f, c in votes if f != 0 and c >= QUARTER_FLAG_MIN_CONF]
    quarter = 0
    if fixes and len(fixes) * 2 > n_ok:  # strict majority of decoded frames agree there is a rotation
        quarter = max(set(fixes), key=fixes.count)
    good_t = [t for t, c in tilts if c >= TILT_FLAG_MIN_CONF]
    tilt = float(np.median(good_t)) if good_t else 0.0
    return {"frames": n_ok, "quarter_fix": quarter, "tilt_deg": round(tilt, 1), "tilt_frames": len(good_t)}


def audit_plan_orientation(
    plan: Any, repo_root: Path, *, samples: int = 3, tilt_flag_deg: float = TILT_FLAG_DEG, use_vlm: bool = False
) -> dict[str, Any]:
    """Audit every clip of `plan`. Container metadata is checked once per source; pixels once per (clip, window).

    Returned lists: `metadata_failures` (portrait / container-rotated sources), `quarter_turn_suspects`
    (`{segment_id, file, fix_rotate_deg, already_applied_deg, via}`) and `tilt_suspects`. A clip that already carries `rotate_deg`
    is audited on the *source* pixels, so its detected fix must equal the applied `rotate_deg` to count as handled.
    With `use_vlm=True` the middle frame of every clip is also put to the local Qwen3-VL four-panel "which one is upright?" probe
    (`vlm_status` = confirmed | uncertain | upright); `uncertain` clips are listed in `vlm_uncertain` for human review, not failed."""
    meta_cache: dict[str, dict[str, Any]] = {}
    metadata_failures: list[dict[str, Any]] = []
    quarter: list[dict[str, Any]] = []
    tilt: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    mids: list[tuple[int, np.ndarray]] = []
    for c in plan.clips:
        p = Path(c.source_path)
        p = p if p.is_absolute() else repo_root / p
        key = str(p)
        if key not in meta_cache:
            meta_cache[key] = probe_orientation_metadata(p) if p.exists() else {"ok": False, "reason": "missing"}
            m = meta_cache[key]
            if not m.get("ok") or m.get("portrait") or m.get("rotated_metadata"):
                metadata_failures.append({"file": p.name, **m})
        if not p.exists():
            continue
        applied = int(getattr(c, "rotate_deg", 0) or 0)
        w = audit_window(p, float(c.in_sec), float(c.out_sec), samples=samples)
        row = {"segment_id": c.segment_id, "file": p.name, "in_sec": c.in_sec, "out_sec": c.out_sec, "applied_rotate_deg": applied, "via": "heuristic", **w}
        rows.append(row)
        if use_vlm:
            cap = cv2.VideoCapture(str(p))
            fr = _read_frame(cap, (float(c.in_sec) + float(c.out_sec)) / 2.0)
            cap.release()
            if fr is not None:
                mids.append((len(rows) - 1, fr))
    if use_vlm and mids:
        for (ri, _), (fix, status, votes) in zip(mids, vlm_upright_rotations([f for _, f in mids])):
            rows[ri]["vlm_status"], rows[ri]["vlm_votes"] = status, votes
            if fix and not rows[ri]["quarter_fix"]:
                rows[ri]["quarter_fix"], rows[ri]["via"] = fix, "vlm"
    for row in rows:
        applied = int(row["applied_rotate_deg"])
        if row["quarter_fix"] != applied:
            quarter.append({**row, "fix_rotate_deg": row["quarter_fix"], "already_applied_deg": applied})
        if abs(row["tilt_deg"]) >= tilt_flag_deg:
            tilt.append(row)
    return {
        "clips": len(plan.clips), "unique_sources": len(meta_cache), "metadata_failures": metadata_failures,
        "quarter_turn_suspects": quarter, "tilt_suspects": tilt, "rows": rows, "vlm_used": use_vlm,
        "vlm_uncertain": [r for r in rows if r.get("vlm_status") == "uncertain"],
        "passed": not (metadata_failures or quarter),
    }


def contact_sheet(items: Iterable[tuple[str, Path, float]], out_path: Path, *, cols: int = 4, cell: tuple[int, int] = (480, 270)) -> Optional[Path]:
    """Labelled thumbnail grid of `(label, video_path, t_sec)` for a human to confirm suspects before any fix is applied."""
    items = list(items)
    if not items:
        return None
    cw, ch = cell
    rows = (len(items) + cols - 1) // cols
    sheet = np.zeros((ch * rows, cw * cols, 3), dtype=np.uint8)
    for k, (label, path, t) in enumerate(items):
        cap = cv2.VideoCapture(str(path))
        fr = _read_frame(cap, t)
        cap.release()
        tile = cv2.resize(fr, (cw, ch), interpolation=cv2.INTER_AREA) if fr is not None else np.zeros((ch, cw, 3), np.uint8)
        cv2.rectangle(tile, (0, ch - 20), (cw, ch), (0, 0, 0), -1)
        cv2.putText(tile, label[:64], (4, ch - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        r, c_ = divmod(k, cols)
        sheet[r * ch : (r + 1) * ch, c_ * cw : (c_ + 1) * cw] = tile
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return out_path
