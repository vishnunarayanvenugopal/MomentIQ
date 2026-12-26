"""Module 04D — v0.8.3 Declarative Story Compiler.

Replaces the hardcoded scratch timeline script with a git-tracked YAML story spec
(`configs/story_v083_first_5min.yaml`) that compiles into a validated `EditPlan`
(`plan_v083_first_5min_demo_1_1x_16x9`).

Technical guarantees
--------------------
* **Disk truth.**  Every referenced video is checked for existence and its exact duration is probed (ffprobe).
  Missing sources are reported all at once; `src_candidates` lets a beat fall back (e.g. `182_front_pov` ->
  `213_vista`) only when the first choice is missing or not upright.
* **Stabilised substitution.**  `01_stabilized_5min/<stem>_stab.mp4` replaces the flat stream when the audit
  reports `reduction_pct >= 8.0`, the stab file covers `out_sec + 0.12 s`, and the file is not blacklisted.
* **Voice-first sizing.**  For every VO group we compute
  `needed = vo_dur + lead_in + breath_cushion(mood) + xfade_losses` and grow the spanned clips (forward first,
  then backward on non-dialogue B-roll) inside `source_duration - 0.06 s`, never into another window of the same
  source file and never past `max_clip_sec`.  If a group still cannot hold `vo_dur + 0.25 s` compilation fails
  with `VoSpanOverflowError` instead of silently truncating speech.  The breath cushion is variable by mood
  (banter 0.38 s / narrative 0.55 s / awe-farewell 0.95 s) — never one uniform robotic gap.
* **30 fps frame grid.**  Every `in_sec`, `out_sec` and `transition_dur_sec` is snapped with
  `round(round(t * 30) / 30, 4)`; no clip may play longer than 9.8 s.
* **FlatManifest identity.**  `stream_id` / `sync_group_id` come from the real `flat_manifest.json` so the
  EditJudge density audit resolves every clip.
* **No silent reuse.**  Two clips may overlap in (source file, time window) only when the later beat declares
  `reuse_of: <earlier beat id>` (an intentional tease -> payoff).
"""

from __future__ import annotations

import inspect
import json
import logging
import math
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import yaml

from vidx.core.schemas import CaptionCue, EditPlan, FlatManifest, FlatStream, TimelineClip

log = logging.getLogger(__name__)

GRID_FPS = 30.0
DEFAULT_STORY_YAML = Path(__file__).resolve().parents[3] / "configs" / "story_v083_first_5min.yaml"

_ALLOWED_BEAT_KEYS = {
    "id", "src", "src_candidates", "in_sec", "out_sec", "role", "audio_mode", "orig", "caption", "vo", "vo_span",
    "breath", "breath_sec", "emotion", "grade", "music", "vfx", "vfx_params", "whats", "subjects", "transition_out",
    "transition_dur_sec", "audio_pre_lap_sec", "expand", "window_limits", "lock_duration", "reuse_of", "generated",
    # v0.9.1: featured on-location music, synthesized thriller bed, exact quarter-turn correction
    "native_music", "native_music_fade_sec", "thrill", "rotate_deg",
}
THRILL_SFX_KINDS = ("heartbeat_swell",)
_ALLOWED_CANDIDATE_KEYS = {"src", "in_sec", "out_sec", "require_upright"}
_EPS = 1e-6
BREATH_SILENCE_LEAD_IN_SEC = 0.62  # `audio.py` voice lead-in after a `breath_silence_cut`


# --------------------------------------------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------------------------------------------
class DeclarativeStoryError(ValueError):
    """The YAML story spec is invalid or cannot be compiled into a safe EditPlan."""


class MissingSourceError(DeclarativeStoryError, FileNotFoundError):
    """One or more referenced source videos do not exist on disk."""


class VoSpanOverflowError(DeclarativeStoryError):
    """A voice-over group cannot fit `vo_dur + hard_floor` inside its spanned clips (speech would be truncated)."""


# --------------------------------------------------------------------------------------------------------------
# Small pure helpers (frame grid, VO duration)
# --------------------------------------------------------------------------------------------------------------
def snap_to_frame_grid(t: float, fps: float = GRID_FPS) -> float:
    """Snap `t` (seconds) to an exact multiple of `1/fps`: `round(round(t * fps) / fps, 4)`."""
    return round(round(float(t) * fps) / fps, 4)


def _frames(t: float, fps: float = GRID_FPS) -> int:
    return int(round(float(t) * fps))


def _ceil_frames(t: float, fps: float = GRID_FPS) -> int:
    return int(math.ceil(float(t) * fps - 1e-6))


def _sec(frames: int, fps: float = GRID_FPS) -> float:
    return round(frames / fps, 4)


def estimate_vo_duration_sec(text: str, wpm: float = 140.0) -> float:
    """Fallback narration length estimate (used only when no TTS pre-synthesis is injected, e.g. fast unit tests)."""
    words = len(re.findall(r"[\w'’-]+", text))
    ellipses = len(re.findall(r"\.\.\.|…", text))
    plain = re.sub(r"\.\.\.|…", " ", text)
    sentence_ends = len(re.findall(r"[.!?]", plain))
    clause = len(re.findall(r"[,;:]", text))
    dashes = len(re.findall(r"[—–]", text))
    return round(words * 60.0 / max(60.0, float(wpm)) + 0.25 * ellipses + 0.18 * sentence_ends + 0.09 * clause + 0.12 * dashes, 3)


def _vo_duration(fn: Optional[Callable[..., Any]], text: str, emotion: Optional[str], wpm: float) -> float:
    """Resolve narration duration through an injected pre-synthesis callable (or the WPM estimator).

    Contract: `fn(text, scene_emotion)` (or `fn(text)`), returning seconds as a number, an object exposing
    `duration_sec`, or a `(wav_path, duration_sec, engine)` style tuple (like `pre_synthesize_calm_narration`).
    """
    if fn is None:
        return estimate_vo_duration_sec(text, wpm)
    try:
        params = [
            p for p in inspect.signature(fn).parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        takes_var = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        params, takes_var = [], True
    res = fn(text, emotion) if (takes_var or len(params) >= 2) else fn(text)
    if isinstance(res, (int, float)):
        dur = float(res)
    elif hasattr(res, "duration_sec"):
        dur = float(res.duration_sec)
    elif isinstance(res, (tuple, list)):
        nums = [x for x in res if isinstance(x, (int, float)) and not isinstance(x, bool)]
        if not nums:
            raise DeclarativeStoryError(f"pre_synthesize_vo_fn returned no duration: {res!r}")
        dur = float(nums[0])
    else:
        raise DeclarativeStoryError(f"pre_synthesize_vo_fn returned unsupported value: {res!r}")
    if not math.isfinite(dur) or dur <= 0.0:
        raise DeclarativeStoryError(f"pre_synthesize_vo_fn returned invalid duration {dur!r} for {text[:48]!r}")
    return dur


def make_pre_synthesize_vo_fn(vo_cache_dir: Path) -> Callable[[str, Optional[str]], float]:
    """Wrap the real Qwen3 storyteller TTS so the compiler sizes spans from *measured* narration length."""

    def _fn(text: str, scene_emotion: Optional[str] = None) -> float:
        from vidx.m05_audio.storyteller_tts import pre_synthesize_calm_narration

        _wav, dur, _engine = pre_synthesize_calm_narration(text, vo_cache_dir, scene_emotion=scene_emotion)
        return float(dur)

    return _fn


# --------------------------------------------------------------------------------------------------------------
# ffprobe helpers
# --------------------------------------------------------------------------------------------------------------
_PROBE_CACHE: dict[tuple[str, int, int], float] = {}


def _probe_duration(path: Path) -> float:
    """Exact container duration in seconds (ffprobe), cached per (path, mtime, size)."""
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    if key not in _PROBE_CACHE:
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True,
            text=True,
        )
        try:
            dur = float(res.stdout.strip())
        except ValueError as exc:
            raise DeclarativeStoryError(f"ffprobe could not read the duration of {path}: {res.stderr.strip()}") from exc
        _PROBE_CACHE[key] = dur
    return _PROBE_CACHE[key]


def _is_upright_landscape(path: Path) -> bool:
    """True when the first video stream is landscape and carries no 90/270 degree rotation metadata."""
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", str(path)],
        capture_output=True,
        text=True,
    )
    try:
        stream = json.loads(res.stdout)["streams"][0]
    except (ValueError, KeyError, IndexError):
        return False
    rot = 0.0
    try:
        rot = float(stream.get("tags", {}).get("rotate", 0) or 0)
    except (TypeError, ValueError):
        rot = 0.0
    for sd in stream.get("side_data_list", []) or []:
        if "rotation" in sd:
            try:
                rot = float(sd["rotation"])
            except (TypeError, ValueError):
                pass
    if int(round(abs(rot))) % 180 != 0:
        return False
    return int(stream.get("width", 0) or 0) >= int(stream.get("height", 0) or 0) > 0


# --------------------------------------------------------------------------------------------------------------
# Spec loading
# --------------------------------------------------------------------------------------------------------------
def _load_spec(yaml_path: Path) -> dict[str, Any]:
    if not Path(yaml_path).exists():
        raise DeclarativeStoryError(f"Story spec not found: {yaml_path}")
    spec = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
    for key in ("plan", "roots", "beats"):
        if key not in spec:
            raise DeclarativeStoryError(f"Story spec is missing the top-level `{key}` section")
    if not spec["beats"]:
        raise DeclarativeStoryError("Story spec has no beats")
    return spec


def _resolve_ref(ref: str, roots: dict[str, str], repo_root: Path) -> Path:
    """`alias:file` -> `<repo>/<roots[alias]>/file`; anything else is a plain (absolute or repo-relative) path."""
    prefix, sep, rest = str(ref).partition(":")
    if sep and prefix in roots:
        base = Path(roots[prefix])
        base = base if base.is_absolute() else repo_root / base
        return base / rest
    p = Path(ref)
    return p if p.is_absolute() else repo_root / p


def _norm_music(value: Any) -> Optional[str]:
    if value is None:
        return None
    if value is False:  # unquoted YAML `off` parses as False
        return "off"
    return str(value)


# --------------------------------------------------------------------------------------------------------------
# Documentary memory cutaways (transparent "imagined" disclosure)
# --------------------------------------------------------------------------------------------------------------
def _render_police_pip_cutaway(
    bg_video: Path,
    evidence_jpg: Path,
    out_mp4: Path,
    *,
    bg_in_sec: float,
    duration_sec: float,
    header_label: str,
    header_sublabel: str,
    width: int = 1920,
    height: int = 1080,
    fps: float = GRID_FPS,
) -> Path:
    """Composite the police-desk thought snapshot over the *blurred real* #209 night-camp footage, under a
    translucent documentary disclosure header (`IMAGINED FLASH · MEMORY RECONSTRUCTION`)."""
    import math as _m

    import cv2
    import numpy as np
    from PIL import Image, ImageDraw

    from vidx.m06_render.vfx import _load_bold_title_font, _load_clean_ui_font, _open_bgr_video_pipe, _sanitize_vfx_text

    ev_bgr = cv2.imread(str(evidence_jpg))
    if ev_bgr is None:
        raise FileNotFoundError(f"Missing police evidence plate: {evidence_jpg}")
    hsv = cv2.cvtColor(ev_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] *= 0.50
    ev_natural = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)

    card_w, card_h = int(width * 0.56), int(height * 0.56)
    ev_resized = cv2.resize(ev_natural, (card_w - 28, card_h - 76), interpolation=cv2.INTER_LANCZOS4)

    cap = cv2.VideoCapture(str(bg_video))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(bg_in_sec * src_fps))
    reads_per_frame = max(1, int(round(src_fps / fps)))

    total_frames = max(15, int(round(duration_sec * fps)))
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    silent_vid = out_mp4.with_suffix(".pip_vid.mp4")
    enc = _open_bgr_video_pipe(silent_vid, width, height, fps)

    hdr_font = _load_bold_title_font(26, condensed=True)
    sub_font = _load_clean_ui_font(19)
    banner_font = _load_bold_title_font(30, condensed=True)
    label = _sanitize_vfx_text(header_label).upper()
    sublabel = _sanitize_vfx_text(header_sublabel).upper()
    last_bg = np.zeros((height, width, 3), dtype=np.uint8)

    for f_i in range(total_frames):
        for _ in range(reads_per_frame):
            ok, bg = cap.read()
            if ok and bg is not None:
                last_bg = cv2.resize(bg, (width, height), interpolation=cv2.INTER_AREA)
            else:
                break

        small = cv2.resize(last_bg, (width // 4, height // 4), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (15, 15), 0)
        # Night footage is very dark: lift exposure toward a readable mid-low luma so the real camp (fairy lights,
        # railing, trees) stays recognisable behind the card, then desaturate slightly.
        luma = float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())
        gain = float(np.clip(58.0 / max(luma, 4.0), 0.9, 4.5))
        lifted = np.clip(small.astype(np.float32) * gain, 0.0, 255.0).astype(np.uint8)
        dim_bg = cv2.resize(lifted, (width, height), interpolation=cv2.INTER_LINEAR)
        bg_hsv = cv2.cvtColor(dim_bg, cv2.COLOR_BGR2HSV).astype(np.float32)
        bg_hsv[:, :, 1] *= 0.80
        dim_bg = cv2.cvtColor(np.clip(bg_hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)

        t = f_i / float(fps)
        enter = min(1.0, f_i / max(1.0, fps * 0.32))
        ease = 1.0 - (1.0 - enter) ** 3
        cx = int((width - card_w) // 2 + 5.0 * _m.sin(1.5 * t))
        cy = int((height - card_h) // 2 + 14 + int((1.0 - ease) * 42) + 3.5 * _m.cos(1.3 * t))

        ov = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(ov)
        # Transparent documentary disclosure header (always on screen, full width)
        draw.rectangle([0, 0, width, 74], fill=(8, 10, 16, 150))
        draw.rectangle([0, 72, width, 74], fill=(255, 206, 88, 210))
        draw.text((36, 20), label, font=banner_font, fill=(255, 226, 150, 245))
        sub_w = draw.textlength(sublabel, font=sub_font)
        draw.text((width - 36 - sub_w, 28), sublabel, font=sub_font, fill=(235, 150, 140, 240))
        # Evidence card
        draw.rounded_rectangle([cx + 8, cy + 12, cx + card_w + 8, cy + card_h + 12], radius=14, fill=(0, 0, 0, int(175 * ease)))
        draw.rounded_rectangle(
            [cx, cy, cx + card_w, cy + card_h],
            radius=12,
            fill=(236, 233, 226, int(246 * ease)),
            outline=(255, 206, 88, int(210 * ease)),
            width=2,
        )
        draw.text((cx + 20, cy + card_h - 54), "VISHNU'S MENTAL FLASH", font=hdr_font, fill=(24, 28, 36, int(245 * ease)))

        rgba = np.array(ov, dtype=np.float32)
        a_ch = rgba[:, :, 3:4] / 255.0
        comp = (rgba[:, :, 2::-1] * a_ch + dim_bg.astype(np.float32) * (1.0 - a_ch)).astype(np.uint8)

        iy0, ix0 = cy + 14, cx + 14
        ih, iw = ev_resized.shape[:2]
        if 0 <= iy0 and iy0 + ih <= height and 0 <= ix0 and ix0 + iw <= width:
            roi = comp[iy0 : iy0 + ih, ix0 : ix0 + iw].astype(np.float32)
            comp[iy0 : iy0 + ih, ix0 : ix0 + iw] = (ev_resized.astype(np.float32) * ease + roi * (1.0 - ease)).astype(np.uint8)

        if enc.stdin is not None:
            enc.stdin.write(comp.tobytes())

    cap.release()
    if enc.stdin is not None:
        enc.stdin.close()
    enc.wait(timeout=180)

    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(silent_vid),
            "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
            "-t", f"{duration_sec:.3f}",
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest", str(out_mp4),
        ],
        check=True,
        capture_output=True,
    )
    silent_vid.unlink(missing_ok=True)
    return out_mp4


def ensure_v083_memory_cutaways(
    project_dir: Path,
    *,
    yaml_path: Path = DEFAULT_STORY_YAML,
    repo_root: Optional[Path] = None,
    force: bool = False,
) -> dict[str, Path]:
    """Render (when missing, stale or `force`) the two disclosed memory cutaways used by the story:

    * `mem_v083_01_police_pip.mp4` — police-desk fantasy over blurred real #209 camp footage, header
      `IMAGINED FLASH · MEMORY RECONSTRUCTION` / `EXHIBIT #360 · POLICE DESK`.
    * `mem_v083_02_real_riders_axe.mp4` — real-face riders + white Himalayan 450 axe pack, stamp
      `6:57 AM · MEMORY RECONSTRUCTION` / `IMAGINED FLASH · STOVE, TORCHES & ONE AXE`.

    Both are rendered long enough (`memory_cutaways.render_sec`) to give the voice-first sizer headroom.
    """
    spec = _load_spec(yaml_path)
    repo = _default_repo_root(project_dir, repo_root)
    return _ensure_memory_from_spec(spec, project_dir, repo, force=force)


def _default_repo_root(project_dir: Path, repo_root: Optional[Path]) -> Path:
    if repo_root is not None:
        return Path(repo_root).resolve()
    pd = Path(project_dir).resolve()
    return pd.parents[1] if len(pd.parents) >= 2 else Path.cwd()


def _ensure_memory_from_spec(spec: dict[str, Any], project_dir: Path, repo_root: Path, *, force: bool) -> dict[str, Path]:
    mem = spec.get("memory_cutaways") or {}
    roots = spec["roots"]
    render_sec = float(mem.get("render_sec", 9.0))

    def _stale(p: Path) -> bool:
        return force or (not p.exists()) or _probe_duration(p) < render_sec - 0.25

    out: dict[str, Path] = {}
    pol = mem.get("police_pip")
    if pol:
        out_p = _resolve_ref(pol["out_file"], roots, repo_root)
        out["police_pip"] = out_p
        if _stale(out_p):
            bg = _resolve_ref(pol["background"], roots, repo_root)
            if not bg.exists():
                raise MissingSourceError(f"Police PiP background footage missing: {bg}")
            log.info("rendering %s (%.1fs)", out_p, render_sec)
            _render_police_pip_cutaway(
                bg,
                _resolve_ref(pol["evidence_image"], roots, repo_root),
                out_p,
                bg_in_sec=float(pol.get("bg_in_sec", 10.4)),
                duration_sec=render_sec,
                header_label=str(pol["header_label"]),
                header_sublabel=str(pol["header_sublabel"]),
            )
    axe = mem.get("real_riders_axe")
    if axe:
        out_p = _resolve_ref(axe["out_file"], roots, repo_root)
        out["real_riders_axe"] = out_p
        if _stale(out_p):
            from vidx.m06_render.memory_cinema import render_living_memory_cutaway_mp4

            log.info("rendering %s (%.1fs)", out_p, render_sec)
            render_living_memory_cutaway_mp4(
                _resolve_ref(axe["plate_image"], roots, repo_root),
                out_p,
                duration_sec=render_sec,
                tone="natural_candid",
                stamp_label=str(axe["stamp_label"]),
                stamp_sublabel=str(axe["stamp_sublabel"]),
            )
    return out


# --------------------------------------------------------------------------------------------------------------
# Compile-time data model
# --------------------------------------------------------------------------------------------------------------
@dataclass
class CompileReport:
    plan_id: str
    vo_duration_source: str = "estimated_wpm"
    clip_count: int = 0
    est_runtime_sec: float = 0.0
    stabilized_segments: list[str] = field(default_factory=list)
    span_fits: list[dict[str, Any]] = field(default_factory=list)
    prelap_adjustments: list[dict[str, Any]] = field(default_factory=list)
    fallbacks: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class _Beat:
    idx: int
    raw: dict[str, Any]
    bid: str
    orig_path: Path
    src_dur: float
    in_f: int
    out_f: int
    mode: str
    orig: bool
    locked: bool
    expand: str
    limits: Optional[tuple[float, float]]
    stab_path: Optional[Path] = None
    stab_dur: float = 0.0
    reuse_of: Optional[str] = None
    generated: Optional[str] = None

    @property
    def dur_f(self) -> int:
        return self.out_f - self.in_f

    @property
    def key(self) -> str:
        return str(self.orig_path)


def _overlaps(a: _Beat, b: _Beat) -> bool:
    return a.key == b.key and a.in_f < b.out_f and b.in_f < a.out_f


def _load_audit(project_dir: Path) -> dict[str, dict[str, Any]]:
    p = Path(project_dir) / "01_stabilized_5min" / "stabilization_audit.json"
    if not p.exists():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return {}
    return {Path(k).name: v for k, v in raw.items() if isinstance(v, dict)}


def _load_stream_index(project_dir: Path, source_dirs: set[Path]) -> dict[str, FlatStream]:
    """Map resolved flat video path -> FlatStream, project manifest first (that is what the judge is fed)."""
    index: dict[str, FlatStream] = {}
    manifests = [Path(project_dir) / "01_flat_streams" / "flat_manifest.json"]
    manifests += [d / "flat_manifest.json" for d in sorted(source_dirs)]
    seen: set[Path] = set()
    for mp in manifests:
        mp = mp.resolve() if mp.exists() else mp
        if mp in seen or not mp.exists():
            continue
        seen.add(mp)
        try:
            man = FlatManifest.model_validate_json(mp.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 — a broken sibling manifest must not abort compilation
            log.warning("could not parse %s: %s", mp, exc)
            continue
        for s in man.flat_streams:
            try:
                key = str(Path(s.flat_video_path).resolve())
            except OSError:
                continue
            index.setdefault(key, s)
    return index


def _load_dialogue_windows(project_dir: Path) -> dict[str, dict[str, Any]]:
    p = Path(project_dir) / "05_audio" / "live_dialogue_clean_windows.json"
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return {}
    return {Path(c.get("source_path", "")).name: c for c in data.get("clips", []) if isinstance(c, dict)}


# --------------------------------------------------------------------------------------------------------------
# Voice-first sizing
# --------------------------------------------------------------------------------------------------------------
@dataclass
class _Sizing:
    max_clip_f: int
    guard_f: int
    window_guard_f: int
    stab_margin_f: int
    max_back_shift_f: float = 30.0
    fps: float = GRID_FPS


def _fwd_cap_frames(b: _Beat, beats: list[_Beat], z: _Sizing, prefer_stab: bool) -> int:
    limit = int(math.floor((b.src_dur - (z.guard_f / z.fps)) * z.fps + _EPS))
    if prefer_stab and b.stab_path is not None:
        limit = min(limit, int(math.floor((b.stab_dur - z.stab_margin_f / z.fps) * z.fps + _EPS)))
    if b.limits is not None:
        limit = min(limit, int(math.floor(b.limits[1] * z.fps + _EPS)))
    for o in beats:
        if o is b or o.key != b.key or _overlaps(o, b):
            continue
        if o.in_f >= b.in_f:
            limit = min(limit, o.in_f - z.window_guard_f)
    return max(0, limit - b.out_f)


def _back_cap_frames(b: _Beat, beats: list[_Beat], z: _Sizing) -> int:
    if b.orig or b.expand == "forward_only":  # never slide the in-point of live speech / protected trims
        return 0
    limit = 0
    if b.expand == "forward":  # default: backward growth is only a small fallback, never a content change
        limit = max(limit, b.in_f - int(math.floor(z.max_back_shift_f)))
    if b.limits is not None:
        limit = max(limit, int(math.ceil(b.limits[0] * z.fps - _EPS)))
    for o in beats:
        if o is b or o.key != b.key or _overlaps(o, b):
            continue
        if o.in_f < b.in_f:
            limit = max(limit, o.out_f + z.window_guard_f)
    return max(0, b.in_f - limit)


def _plan_expansion(group: list[_Beat], beats: list[_Beat], extra_f: int, z: _Sizing, prefer_stab: bool) -> tuple[dict[int, tuple[int, int]], int]:
    """Water-fill `extra_f` frames across the group, honouring each clip's source/window/hold-ceiling headroom.

    Two passes: every clip first grows on its *preferred* side (forward = later `out_sec`, the default; `backward`
    clips slide `in_sec` earlier), and only the remainder is spread over each clip's *fallback* side.  So declared
    in-points move only when forward headroom across the whole group is exhausted.  Live dialogue and
    `forward_only` clips never slide their in-point.

    Returns ({beat idx: (frames_forward, frames_backward)}, frames actually achieved).
    """
    caps: dict[int, tuple[int, int, int]] = {}
    for b in group:
        if b.locked:
            caps[b.idx] = (0, 0, 0)
            continue
        room = max(0, z.max_clip_f - b.dur_f)
        caps[b.idx] = (min(_fwd_cap_frames(b, beats, z, prefer_stab), room), min(_back_cap_frames(b, beats, z), room), room)
    given: dict[int, list[int]] = {b.idx: [0, 0] for b in group}  # [forward, backward]

    def side_room(b: _Beat, side: int) -> int:
        g = given[b.idx]
        return max(0, min(caps[b.idx][side] - g[side], caps[b.idx][2] - g[0] - g[1]))

    remaining = extra_f

    def run(side_of: Callable[[_Beat], Optional[int]]) -> None:
        nonlocal remaining
        while remaining > 0:
            active = [b for b in group if side_of(b) is not None and side_room(b, side_of(b)) > 0]  # type: ignore[arg-type]
            if not active:
                return
            share = int(math.ceil(remaining / len(active)))
            gave = 0
            for b in active:
                if gave >= remaining:
                    break
                side = side_of(b)
                assert side is not None
                k = min(share, remaining - gave, side_room(b, side))
                given[b.idx][side] += k
                gave += k
            if gave == 0:
                return
            remaining -= gave

    run(lambda b: 1 if b.expand == "backward" else 0)
    run(lambda b: None if b.expand == "forward_only" else (0 if b.expand == "backward" else 1))
    return {i: (g[0], g[1]) for i, g in given.items()}, extra_f - remaining


# --------------------------------------------------------------------------------------------------------------
# Public compiler
# --------------------------------------------------------------------------------------------------------------
def compile_declarative_story_plan(
    yaml_path: Path,
    project_dir: Path,
    *,
    pre_synthesize_vo_fn: Optional[Callable[..., Any]] = None,
    repo_root: Optional[Path] = None,
    ensure_memory: bool = True,
) -> EditPlan:
    """Compile the declarative YAML story into a validated `EditPlan` (see module docstring for guarantees)."""
    plan, _report = compile_declarative_story_plan_with_report(
        yaml_path,
        project_dir,
        pre_synthesize_vo_fn=pre_synthesize_vo_fn,
        repo_root=repo_root,
        ensure_memory=ensure_memory,
    )
    return plan


def compile_declarative_story_plan_with_report(
    yaml_path: Path,
    project_dir: Path,
    *,
    pre_synthesize_vo_fn: Optional[Callable[..., Any]] = None,
    repo_root: Optional[Path] = None,
    ensure_memory: bool = True,
) -> tuple[EditPlan, CompileReport]:
    spec = _load_spec(Path(yaml_path))
    project_dir = Path(project_dir)
    repo = _default_repo_root(project_dir, repo_root)
    roots: dict[str, str] = spec["roots"]
    d = {
        "frame_rate": 30, "vo_wpm": 140.0, "vo_lead_in_sec": 0.36, "max_clip_sec": 9.8, "source_guard_sec": 0.06,
        "window_guard_sec": 0.0667, "hard_floor_sec": 0.25, "max_backward_shift_sec": 1.0, "stab_min_reduction_pct": 8.0, "stab_cover_margin_sec": 0.12,
        "stab_blacklist": ["flowstate_022_16x9.mp4", "flowstate_034_16x9.mp4", "flowstate_043_16x9.mp4"],
    }
    d.update(spec.get("defaults") or {})
    fps = float(d["frame_rate"])
    if abs(fps - GRID_FPS) > _EPS:
        raise DeclarativeStoryError(f"Only the 30 fps frame grid is supported (got {fps})")
    cushions = {"banter": 0.38, "narrative": 0.55, "awe": 0.95}
    cushions.update(spec.get("breath_cushion_sec") or {})
    emo_breath: dict[str, str] = dict(spec.get("emotion_breath_default") or {})

    plan_meta = spec["plan"]
    report = CompileReport(plan_id=str(plan_meta["plan_id"]))
    report.vo_duration_source = "synthesized" if pre_synthesize_vo_fn is not None else "estimated_wpm"

    # ---- 0. memory cutaways ------------------------------------------------------------------------------
    if ensure_memory and any(b.get("generated") for b in spec["beats"]):
        _ensure_memory_from_spec(spec, project_dir, repo, force=False)

    # ---- 1. resolve sources (existence + upright + exact duration) ---------------------------------------
    raw_beats = spec["beats"]
    seen_ids: set[str] = set()
    missing: list[str] = []
    resolved: list[tuple[dict[str, Any], Path, float, float, float]] = []  # raw, path, in, out, src_dur
    for i, raw in enumerate(raw_beats):
        unknown = set(raw) - _ALLOWED_BEAT_KEYS
        if unknown:
            raise DeclarativeStoryError(f"Beat #{i + 1} ({raw.get('id')}) has unknown keys: {sorted(unknown)}")
        bid = str(raw.get("id") or f"beat_{i + 1:03d}")
        if bid in seen_ids:
            raise DeclarativeStoryError(f"Duplicate beat id: {bid}")
        seen_ids.add(bid)
        raw["id"] = bid
        cands: list[dict[str, Any]]
        if "src_candidates" in raw:
            cands = list(raw["src_candidates"])
            for c in cands:
                bad = set(c) - _ALLOWED_CANDIDATE_KEYS
                if bad:
                    raise DeclarativeStoryError(f"Beat {bid}: unknown candidate keys {sorted(bad)}")
        elif "src" in raw:
            cands = [{"src": raw["src"], "in_sec": raw.get("in_sec"), "out_sec": raw.get("out_sec")}]
        else:
            raise DeclarativeStoryError(f"Beat {bid} needs `src` or `src_candidates`")
        chosen = None
        tried: list[str] = []
        for ci, c in enumerate(cands):
            p = _resolve_ref(c["src"], roots, repo)
            if not p.exists():
                tried.append(f"{p} (missing)")
                continue
            if c.get("require_upright") and not _is_upright_landscape(p):
                tried.append(f"{p} (not upright landscape)")
                continue
            in_s = c.get("in_sec", raw.get("in_sec"))
            out_s = c.get("out_sec", raw.get("out_sec"))
            if in_s is None or out_s is None:
                raise DeclarativeStoryError(f"Beat {bid}: in_sec/out_sec are required")
            chosen = (p, float(in_s), float(out_s))
            if ci > 0:
                report.fallbacks.append({"beat": bid, "used": str(p), "rejected": tried})
            break
        if chosen is None:
            missing.append(f"{bid}: " + "; ".join(tried))
            continue
        resolved.append((raw, chosen[0], chosen[1], chosen[2], _probe_duration(chosen[0])))
    if missing:
        raise MissingSourceError("Referenced source videos are unavailable:\n  " + "\n  ".join(missing))

    # ---- 2. build beats ---------------------------------------------------------------------------------
    audit = _load_audit(project_dir)
    stab_dir = project_dir / "01_stabilized_5min"
    blacklist = {str(x) for x in d["stab_blacklist"]}
    beats: list[_Beat] = []
    for i, (raw, path, in_s, out_s, src_dur) in enumerate(resolved):
        bid = raw["id"]
        mode = str(raw.get("audio_mode", "cinematic_ambient"))
        if mode == "muted":
            raise DeclarativeStoryError(f"Beat {bid}: audio_mode 'muted' is forbidden (use cinematic_ambient)")
        if mode not in ("dialogue", "cinematic_ambient"):
            raise DeclarativeStoryError(f"Beat {bid}: unsupported audio_mode {mode!r}")
        orig = bool(raw.get("orig", False))
        if orig != (mode == "dialogue"):
            raise DeclarativeStoryError(f"Beat {bid}: `orig` must be true exactly when audio_mode is dialogue")
        if raw.get("caption") and not orig:
            raise DeclarativeStoryError(f"Beat {bid}: `caption` is only valid on live-dialogue beats")
        if raw.get("vo") and orig:
            raise DeclarativeStoryError(f"Beat {bid}: a beat cannot carry both live dialogue and voice-over")
        native_music = bool(raw.get("native_music", False))
        if native_music and (orig or raw.get("vo")):
            raise DeclarativeStoryError(f"Beat {bid}: `native_music` beats carry neither live dialogue nor voice-over (the real music is the audio)")
        if raw.get("thrill") is not None and str(raw["thrill"]) not in THRILL_SFX_KINDS:
            raise DeclarativeStoryError(f"Beat {bid}: unknown thrill sfx {raw['thrill']!r} (allowed: {list(THRILL_SFX_KINDS)})")
        if int(raw.get("rotate_deg", 0) or 0) not in (0, 90, 180, 270):
            raise DeclarativeStoryError(f"Beat {bid}: rotate_deg must be one of 0/90/180/270")
        if int(raw.get("rotate_deg", 0) or 0) and (raw.get("vfx") or raw.get("generated")):
            raise DeclarativeStoryError(f"Beat {bid}: rotate_deg cannot be combined with `vfx` / generated cutaways")
        expand = str(raw.get("expand", "forward"))
        if expand not in ("forward", "forward_only", "backward", "both"):
            raise DeclarativeStoryError(f"Beat {bid}: bad expand {expand!r}")
        wl = raw.get("window_limits")
        in_f, out_f = _frames(snap_to_frame_grid(in_s)), _frames(snap_to_frame_grid(out_s))
        if in_f < 0 or out_f <= in_f:
            raise DeclarativeStoryError(f"Beat {bid}: invalid window [{in_s}, {out_s}]")
        if out_f / fps > src_dur - 0.0 + _EPS:
            raise DeclarativeStoryError(f"Beat {bid}: out_sec {out_s} exceeds source duration {src_dur:.3f}s of {path.name}")
        beat = _Beat(
            idx=i, raw=raw, bid=bid, orig_path=path.resolve(), src_dur=src_dur, in_f=in_f, out_f=out_f, mode=mode,
            orig=orig, locked=bool(raw.get("lock_duration", False)), expand=expand,
            limits=(float(wl[0]), float(wl[1])) if wl else None, reuse_of=raw.get("reuse_of"),
            generated=raw.get("generated"),
        )
        # stabilised candidate (eligibility only; the final choice is made after sizing)
        if path.name not in blacklist and not raw.get("generated") and stab_dir.exists():
            rec = audit.get(path.name)
            cand = stab_dir / f"{path.stem}_stab.mp4"
            if rec and cand.exists():
                red = rec.get("reduction_pct", rec.get("trans_reduction_pct"))
                audio_ok = (not (orig or native_music)) or bool(rec.get("has_audio", True))
                if red is not None and float(red) >= float(d["stab_min_reduction_pct"]) and audio_ok:
                    beat.stab_path, beat.stab_dur = cand, _probe_duration(cand)
        beats.append(beat)

    # ---- 3. span structure + reuse validation -----------------------------------------------------------
    n = len(beats)
    ids = {b.bid: b for b in beats}
    for b in beats:
        if b.raw.get("vo") is not None:
            span = int(b.raw.get("vo_span", 1) or 1)
            if span < 1 or b.idx + span > n:
                raise DeclarativeStoryError(f"Beat {b.bid}: vo_span={span} runs past the end of the timeline")
            for k in range(1, span):
                m = beats[b.idx + k]
                if m.raw.get("vo") is not None:
                    raise DeclarativeStoryError(f"Beat {b.bid}: vo_span covers {m.bid}, which has its own voice-over")
                if m.orig:
                    raise DeclarativeStoryError(f"Beat {b.bid}: vo_span covers live-dialogue beat {m.bid}")
                if m.raw.get("native_music"):
                    raise DeclarativeStoryError(f"Beat {b.bid}: vo_span covers native-music beat {m.bid}")
        elif b.raw.get("vo_span", 1) not in (1, None):
            raise DeclarativeStoryError(f"Beat {b.bid}: vo_span without vo text")
    _validate_reuse(beats, ids)

    # ---- 4. voice-first sizing --------------------------------------------------------------------------
    z = _Sizing(
        max_clip_f=int(math.floor(float(d["max_clip_sec"]) * fps + _EPS)),
        guard_f=_ceil_frames(float(d["source_guard_sec"])),
        window_guard_f=_ceil_frames(float(d["window_guard_sec"])),
        stab_margin_f=_ceil_frames(float(d["stab_cover_margin_sec"])),
        max_back_shift_f=float(d["max_backward_shift_sec"]) * fps,
    )
    base_lead_in = float(d["vo_lead_in_sec"])
    for b in beats:
        text = b.raw.get("vo")
        if not text:
            continue
        # mirror `audio.py`: after a `breath_silence_cut` the voice enters 0.62 s late (raw ambience first), so the span needs it
        lead_in = base_lead_in
        if b.idx > 0 and str(beats[b.idx - 1].raw.get("transition_out", "cut")) == "breath_silence_cut":
            lead_in = max(lead_in, BREATH_SILENCE_LEAD_IN_SEC)
        span = int(b.raw.get("vo_span", 1) or 1)
        group = beats[b.idx : b.idx + span]
        emotion = b.raw.get("emotion")
        vo_dur = _vo_duration(pre_synthesize_vo_fn, str(text), emotion, float(d["vo_wpm"]))
        if "breath_sec" in b.raw:
            cushion = float(b.raw["breath_sec"])
        else:
            klass = str(b.raw.get("breath") or emo_breath.get(str(emotion), "narrative"))
            if klass not in cushions:
                raise DeclarativeStoryError(f"Beat {b.bid}: unknown breath class {klass!r}")
            cushion = float(cushions[klass])
        xf_loss = sum(
            snap_to_frame_grid(float(g.raw.get("transition_dur_sec", 0.0) or 0.0))
            for g in group
            if str(g.raw.get("transition_out", "cut")).startswith("xfade_")
        )
        needed_s = vo_dur + lead_in + cushion + xf_loss
        needed_f = _ceil_frames(needed_s)
        cur_f = sum(g.dur_f for g in group)
        record = {
            "beat": b.bid, "span": span, "vo_sec": round(vo_dur, 3), "cushion_sec": cushion, "xfade_loss_sec": round(xf_loss, 3),
            "needed_sec": round(needed_s, 3), "declared_sec": _sec(cur_f), "expanded": False,
        }
        if needed_f > cur_f:
            want = needed_f - cur_f
            chosen_plan: Optional[dict[int, tuple[int, int]]] = None
            best: tuple[dict[int, tuple[int, int]], int] = ({}, -1)
            for prefer_stab in (True, False):
                deltas, got = _plan_expansion(group, beats, want, z, prefer_stab)
                if got > best[1]:
                    best = (deltas, got)
                if got >= want:
                    chosen_plan = deltas
                    break
            deltas = chosen_plan if chosen_plan is not None else best[0]
            for g in group:
                fwd, back = deltas.get(g.idx, (0, 0))
                g.out_f += fwd
                g.in_f -= back
            record["expanded"] = True
        final_f = sum(g.dur_f for g in group)
        record["final_sec"] = _sec(final_f)
        floor_f = _ceil_frames(vo_dur + float(d["hard_floor_sec"]))
        if final_f < floor_f:
            raise VoSpanOverflowError(
                f"Voice-over group at {b.bid} (x{span}) cannot hold its narration: needs >= {floor_f / fps:.2f}s "
                f"(vo {vo_dur:.2f}s + {d['hard_floor_sec']}s) but the spanned clips can only reach {final_f / fps:.2f}s. "
                "Shorten the voice-over or widen the spanned windows."
            )
        if final_f < needed_f - 3:  # >3 frames short of the full breath cushion
            msg = (
                f"{b.bid}: breath cushion reduced — wanted {needed_f / fps:.2f}s for VO {vo_dur:.2f}s "
                f"but spanned clips can only reach {final_f / fps:.2f}s"
            )
            record["reduced_cushion"] = True
            report.warnings.append(msg)
            log.warning(msg)
        report.span_fits.append(record)

    # ---- 5. final invariants -----------------------------------------------------------------------------
    for b in beats:
        if b.dur_f > z.max_clip_f:
            raise DeclarativeStoryError(f"Beat {b.bid}: plays {b.dur_f / fps:.2f}s, above the {d['max_clip_sec']}s hold ceiling")
        if b.in_f < 0 or b.out_f / fps > b.src_dur + _EPS:
            raise DeclarativeStoryError(f"Beat {b.bid}: window escapes source file")
    _validate_reuse(beats, ids)

    # ---- 6. materialise clips ---------------------------------------------------------------------------
    streams = _load_stream_index(project_dir, {b.orig_path.parent for b in beats})
    dlg = _load_dialogue_windows(project_dir)
    clips: list[TimelineClip] = []
    captions: list[CaptionCue] = []
    cursor = 0.0
    for b in beats:
        raw = b.raw
        seg_id = f"seg_{b.idx + 1:03d}"
        in_s, out_s = snap_to_frame_grid(b.in_f / fps), snap_to_frame_grid(b.out_f / fps)

        src_path = b.orig_path
        if b.stab_path is not None and b.stab_dur + 1e-3 >= out_s + float(d["stab_cover_margin_sec"]):
            src_path = b.stab_path.resolve()
            report.stabilized_segments.append(seg_id)

        trans = str(raw.get("transition_out", "cut"))
        tdur = snap_to_frame_grid(float(raw.get("transition_dur_sec", 0.0) or 0.0)) if trans.startswith("xfade_") else 0.0
        if trans.startswith("xfade_"):
            if tdur <= 0.0:
                raise DeclarativeStoryError(f"Beat {b.bid}: {trans} needs transition_dur_sec > 0")
            if tdur > 0.5 * (out_s - in_s):
                raise DeclarativeStoryError(f"Beat {b.bid}: transition {tdur}s is longer than half the clip")

        pre = round(min(0.65, max(0.0, float(raw.get("audio_pre_lap_sec", 0.0) or 0.0))), 3)
        if pre > 0.0 and pre > in_s + _EPS:
            clamped = math.floor(in_s * fps + _EPS) / fps
            report.prelap_adjustments.append({"beat": b.bid, "requested": pre, "applied": round(clamped, 3), "reason": "source has less lead-in than the J-cut"})
            pre = round(clamped, 3) if clamped >= 0.15 else 0.0
        if b.orig:
            w = dlg.get(b.orig_path.name)
            if w:
                lo, hi = float(w.get("safe_in_sec", 0.0)), float(w.get("safe_out_sec", 1e9))
                if in_s < lo - 0.05 or out_s > hi + 0.05:
                    report.warnings.append(f"{b.bid}: dialogue window [{in_s},{out_s}] leaves Whisper-safe [{lo},{hi}]")
                # Whisper word spans are approximate: only audit a boundary the story moved off the verified safe edge.
                check_in = abs(in_s - lo) > 0.05
                check_out = abs(out_s - hi) > 0.05
                for word in w.get("whisper_words_in_window", []) or []:
                    ws, we = float(word.get("start", 0.0)), float(word.get("end", 0.0))
                    text_w = str(word.get("word", "")).strip()
                    if check_out and ws + 0.06 < out_s < we - 0.06:
                        report.warnings.append(
                            f"{b.bid}: out_sec {out_s} may cut mid-word '{text_w}' (Whisper {ws:.2f}-{we:.2f}s; safe end is {hi}) — trailing speech could be clipped"
                        )
                    if check_in and ws + 0.06 < in_s < we - 0.06:
                        report.warnings.append(f"{b.bid}: in_sec {in_s} may start mid-word '{text_w}' (Whisper {ws:.2f}-{we:.2f}s)")

        stream = streams.get(str(b.orig_path))
        role = str(raw.get("role") or (stream.view_role if stream else ("rear_selfie" if "rear_selfie" in b.orig_path.name else "front_pov")))
        vo = raw.get("vo")
        clip = TimelineClip(
            segment_id=seg_id,
            shot_id=f"shot_{seg_id}",
            stream_id=stream.stream_id if stream else f"stream_{seg_id}",
            sync_group_id=stream.sync_group_id if stream else f"sg_{seg_id}",
            view_role=role,
            source_path=_display_path(src_path, repo),
            in_sec=in_s,
            out_sec=out_s,
            speed=1.0,
            has_original_speech=b.orig,
            voiceover_text=str(vo) if vo else None,
            whats_happening=str(raw.get("whats", "")),
            audio_mode=b.mode,  # type: ignore[arg-type]
            transition_out=trans,  # type: ignore[arg-type]
            transition_dur_sec=tdur,
            caption_beat=(str(raw.get("caption")) if (b.orig and raw.get("caption")) else None),  # live speech the VLM gate compares against
            visual_effect=raw.get("vfx"),
            vfx_params=dict(raw.get("vfx_params") or {}),
            audio_pre_lap_sec=pre,
            color_grade_preset=raw.get("grade"),
            scene_emotion=raw.get("emotion"),
            music_cue=_norm_music(raw.get("music")),
            vo_span_clips=int(raw.get("vo_span", 1) or 1) if vo else 1,
            expected_visual_subjects=[str(s) for s in (raw.get("subjects") or [])],
            native_music=bool(raw.get("native_music", False)),
            native_music_fade_sec=round(min(3.0, max(0.4, float(raw.get("native_music_fade_sec", 1.2) or 1.2))), 3),
            thrill_sfx=(str(raw["thrill"]) if raw.get("thrill") else None),  # type: ignore[arg-type]
            rotate_deg=int(raw.get("rotate_deg", 0) or 0),  # type: ignore[arg-type]
        )
        clips.append(clip)

        played = out_s - in_s
        if b.orig and raw.get("caption"):
            words = str(raw["caption"]).split()
            mid = max(2, len(words) // 2)
            p1, p2 = " ".join(words[:mid]), " ".join(words[mid:])
            captions.append(CaptionCue(cue_id=f"cue_{seg_id}_0", start_sec=round(cursor + 0.18, 3), end_sec=round(cursor + played * 0.50, 3), text=p1, speaker="conversation", style="kinetic_karaoke"))
            if p2:
                captions.append(CaptionCue(cue_id=f"cue_{seg_id}_1", start_sec=round(cursor + played * 0.52, 3), end_sec=round(cursor + played - 0.20, 3), text=p2, speaker="conversation", style="kinetic_karaoke"))
        is_last = b.idx == n - 1
        cursor += played - (tdur if (not is_last and trans.startswith("xfade_")) else 0.0)

    report.clip_count = len(clips)
    report.est_runtime_sec = round(cursor, 3)

    plan = EditPlan(
        project=str(plan_meta.get("project", project_dir.name)),
        plan_id=str(plan_meta["plan_id"]),
        story_id=str(plan_meta["story_id"]),
        title=str(plan_meta["title"]),
        format_preset=plan_meta.get("format_preset", "youtube_vlog_16x9"),
        width=int(plan_meta.get("width", 1920)),
        height=int(plan_meta.get("height", 1080)),
        fps=float(plan_meta.get("fps", 30.0)),
        target_lufs=float(plan_meta.get("target_lufs", -14.0)),
        music_mood=str(plan_meta.get("music_mood", "multi_movement_vault")),
        music_bpm=float(plan_meta.get("music_bpm", 93.8)),
        enable_auto_vo_when_silent=bool(plan_meta.get("enable_auto_vo_when_silent", True)),
        clips=clips,
        captions=captions,
        retention_notes=_retention_notes(report, d, cushions),
    )
    return plan, report


def _display_path(p: Path, repo: Path) -> str:
    try:
        return p.resolve().relative_to(repo.resolve()).as_posix()
    except ValueError:
        return str(p.resolve())


def _validate_reuse(beats: list[_Beat], ids: dict[str, _Beat]) -> None:
    """Overlapping (source file, time window) pairs are legal only as a declared `reuse_of` tease -> payoff."""
    for b in beats:
        if b.reuse_of is not None:
            src = ids.get(str(b.reuse_of))
            if src is None or src.idx >= b.idx:
                raise DeclarativeStoryError(f"Beat {b.bid}: reuse_of must name an EARLIER beat (got {b.reuse_of!r})")
    for i, a in enumerate(beats):
        for b in beats[i + 1 :]:
            if not _overlaps(a, b):
                continue
            if b.reuse_of == a.bid:
                continue
            raise DeclarativeStoryError(
                f"Undeclared source reuse: {a.bid} [{a.in_f / GRID_FPS:.2f}..{a.out_f / GRID_FPS:.2f}] overlaps "
                f"{b.bid} [{b.in_f / GRID_FPS:.2f}..{b.out_f / GRID_FPS:.2f}] in {a.orig_path.name}"
            )
    for b in beats:
        if b.reuse_of is not None and not _overlaps(ids[str(b.reuse_of)], b):
            raise DeclarativeStoryError(f"Beat {b.bid}: declares reuse_of {b.reuse_of} but the windows no longer overlap — drop the annotation")


def _retention_notes(report: CompileReport, d: dict[str, Any], cushions: dict[str, float]) -> list[str]:
    spans = [s for s in report.span_fits if s["expanded"]]
    return [
        f"v0.8.3 declarative compile: {report.clip_count} beats, est. {report.est_runtime_sec:.1f}s, 30 fps frame-grid snapped, no hold above {d['max_clip_sec']}s.",
        f"Voice-first sizing ({report.vo_duration_source}): {len(report.span_fits)} VO groups, {len(spans)} widened; variable breath cushions {dict(cushions)} (never a uniform gap).",
        f"2-pass stabilised streams substituted on {len(report.stabilized_segments)} segments (reduction >= {d['stab_min_reduction_pct']}%).",
        "Imagined memory cutaways carry a transparent on-screen disclosure (`IMAGINED FLASH · MEMORY RECONSTRUCTION`).",
    ] + [f"WARNING {w}" for w in report.warnings]


__all__ = [
    "CompileReport",
    "DEFAULT_STORY_YAML",
    "DeclarativeStoryError",
    "MissingSourceError",
    "VoSpanOverflowError",
    "compile_declarative_story_plan",
    "compile_declarative_story_plan_with_report",
    "ensure_v083_memory_cutaways",
    "estimate_vo_duration_sec",
    "make_pre_synthesize_vo_fn",
    "snap_to_frame_grid",
]
