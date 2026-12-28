"""Phase 1C — Disk-safe rolling batch crawler: 4-direction shot-window index + greedy 1080p extraction ($0.00).

One master at a time, never more than ``DiskGuard.max_scratch_gb`` of scratch, never below the 10 GB free-space floor:

1. **Index decode** (one ffmpeg pass): ``[0:v:1][0:v:0]hstack`` (LRV lens-order convention), optional gyro-roll
   ``sendcmd``, ``fps=0.5``, ``split=4`` into four ``v360`` flat views at yaw 0/90/180/270 (640x360, ``h_fov=100`` so
   neighbours overlap) -> JPEG frames, plus a 48 kHz FLAC of the audio.
2. **Cheap local signals** per window and direction: clarity (Laplacian), exposure, faces (Apple Vision via
   ``multimodal_enrichment``), frame-difference motion, novelty, fire; per window: music / speech SNR / wind /
   laughter peaks from ``analyze_audio_forensics``.
3. **Greedy extraction** of the best 1–2 directions of every window where a cheap signal fires -> 1080p HEVC 6 Mbps
   into ``01_flat_streams_v2/`` while the master is available.
4. **Verify** (ffprobe duration / height, DB window count), append an fsynced row to the resume ledger, then — for
   scratch masters only — ``DiskGuard.safe_purge``.
5. Frames and FLAC are queued in ``shot_window_index.sqlite`` (``gpu_queue``) for the decoupled GPU pass
   (Qwen3-VL-4B closed-vocab JSON, whisper-large-v3-turbo word timestamps). No GPU model runs here.

Modes
-----
``local_dcim_mode1``   masters under ``Desktop/DCIM`` are read **in place** (0 GB scratch) and are never deleted.
``remote_drive_batch`` a master already downloaded by the Orchestrator into ``$SCRATCH`` (read-only gdrive scope); md5 is
                       checked against Drive's ``md5Checksum`` and only that scratch file is purged afterwards.

Hard guardrails: 100% local FFmpeg + MLX. ``GEMINI_API_KEY`` and friends are removed from the process environment for
the duration of a crawl and from every subprocess environment (``zero_cost_env``); no network client is imported.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence

import numpy as np

from vidx.core.hardware_profile import HardwareProfile
from vidx.m03_intel import shot_window_index as swi
from vidx.m03_intel.shot_window_index import DiskFloorError, DiskGuard, PurgeRefusedError

log = logging.getLogger("vidx.rolling_batch_crawler")

PIPELINE_VERSION = swi.PIPELINE_VERSION
MODES = ("local_dcim_mode1", "remote_drive_batch")

INDEX_FPS = 0.5
WINDOW_SEC = 1.0 / INDEX_FPS
MIN_TAIL_WINDOW_SEC = 0.5
FRAME_W, FRAME_H = 640, 360
INDEX_H_FOV = 100
FLAT_H_FOV = 82
LENS_FOV = 193  # the audit's tested fisheye FOV (reframe presets still say 196)
EXTRACT_W, EXTRACT_H = 1920, 1080
EXTRACT_BITRATE_K = 6000
IST = _dt.timezone(_dt.timedelta(hours=5, minutes=30))

# $0 guardrail: nothing in this process (or its children) may see a billable key.
ZERO_COST_ENV_VARS: tuple[str, ...] = (
    "GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_CLOUD_PROJECT",
)

_VID_RE = re.compile(r"^(?:PRO_)?VID_(\d{8})_(\d{6})_(\d{2})_(\d{3,4})\.(insv|mp4)$", re.IGNORECASE)


class CrawlerError(RuntimeError):
    pass


# --------------------------------------------------------------------------------------------------
# 0. $0 guardrail
# --------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def zero_cost_env() -> Iterator[None]:
    """Hide cloud-billing env vars from this process for the duration of the block, then restore them."""
    saved = {k: os.environ.pop(k) for k in ZERO_COST_ENV_VARS if k in os.environ}
    if saved:
        log.warning("zero-cost guardrail: ignoring %s (crawler is 100%% local)", sorted(saved))
    try:
        yield
    finally:
        os.environ.update(saved)


def scrubbed_env() -> dict[str, str]:
    """Environment for subprocesses: current env minus every ``ZERO_COST_ENV_VARS`` entry."""
    return {k: v for k, v in os.environ.items() if k not in ZERO_COST_ENV_VARS}


def assert_zero_cost() -> None:
    leaked = [k for k in ZERO_COST_ENV_VARS if os.environ.get(k)]
    if leaked:
        raise CrawlerError(f"zero-cost guardrail breached, cloud env visible: {leaked}")


# --------------------------------------------------------------------------------------------------
# 1. Paths, clip sources
# --------------------------------------------------------------------------------------------------
@dataclass
class CrawlerPaths:
    project_dir: Path

    def __post_init__(self) -> None:
        self.project_dir = Path(self.project_dir)

    @property
    def flat_dir(self) -> Path:
        return self.project_dir / "01_flat_streams_v2"

    @property
    def intel_dir(self) -> Path:
        return self.project_dir / "03_intel"

    @property
    def jsonl_dir(self) -> Path:
        return self.intel_dir / "shot_windows_v2"

    @property
    def db_path(self) -> Path:
        return self.intel_dir / "shot_window_index.sqlite"

    @property
    def ledger_path(self) -> Path:
        return self.intel_dir / "crawler_v2_ledger.jsonl"

    @property
    def frames_dir(self) -> Path:
        return self.intel_dir / "frames"

    @property
    def flac_dir(self) -> Path:
        return self.intel_dir / "audio_flac"

    @property
    def cmd_dir(self) -> Path:
        return self.intel_dir / "gyro_roll_cmds"


@dataclass
class ClipSource:
    path: Path
    clip_key: str
    date: str
    seq: int
    wall_clock_start: str  # ISO with +05:30
    source_kind: str  # "insv" | "mp4_single_lens"
    where: str  # "local_dcim" | "drive_scratch"
    expected_md5: Optional[str] = None
    chapter_hint: Optional[str] = None

    @property
    def size_gb(self) -> float:
        try:
            return self.path.stat().st_size / swi.GB
        except OSError:
            return 0.0


def parse_master_name(name: str) -> Optional[dict[str, Any]]:
    """``VID_20251225_200843_00_199.insv`` -> date/clock/seq/kind (``_10_`` = single-lens mp4)."""
    m = _VID_RE.match(name)
    if not m:
        return None
    ymd, hms, lens, seq, _ext = m.groups()
    start = _dt.datetime.strptime(ymd + hms, "%Y%m%d%H%M%S").replace(tzinfo=IST)
    kind = "insv" if m.group(5).lower() == "insv" else "mp4_single_lens"
    return {
        "date": swi.normalize_date(ymd), "seq": int(seq), "clip_key": swi.make_clip_key(ymd, seq),
        "wall_clock_start": start.isoformat(), "source_kind": kind, "lens_code": lens,
    }


def make_source(path: Path | str, *, where: str, expected_md5: Optional[str] = None,
                chapter_hint: Optional[str] = None) -> ClipSource:
    p = Path(path)
    info = parse_master_name(p.name)
    if info is None:
        raise ValueError(f"not an Insta360 master name: {p.name}")
    return ClipSource(path=p, clip_key=info["clip_key"], date=info["date"], seq=info["seq"],
                      wall_clock_start=info["wall_clock_start"], source_kind=info["source_kind"], where=where,
                      expected_md5=expected_md5, chapter_hint=chapter_hint)


def load_audit_plan(plan_json: Path | str) -> dict[str, Any]:
    return json.loads(Path(plan_json).read_text(encoding="utf-8"))


def chapter_hints_from_plan(plan: Mapping[str, Any]) -> dict[str, str]:
    return {r["clip"]: str(r["chapter"]).lower() for r in plan.get("clip_table", []) if r.get("clip") and r.get("chapter")}


def discover_local_dcim_mode1(
    dcim_dir: Path | str,
    plan_json: Path | str | None = None,
    *,
    chapter_hints: Optional[Mapping[str, str]] = None,
) -> list[ClipSource]:
    """The Mode-1 local manifest (the audit's ``local_dcim_read_in_place`` entries, 38 clips) -> sources.

    Without a plan, falls back to every non-empty ``VID_*.insv`` in ``dcim_dir`` inside the trip window
    (2025-12-21..27). Files that no longer exist locally are skipped.
    """
    dcim = Path(dcim_dir)
    hints = dict(chapter_hints or {})
    names: list[str] = []
    if plan_json is not None:
        plan = load_audit_plan(plan_json)
        hints = hints or chapter_hints_from_plan(plan)
        for ent in plan.get("runtime", {}).get("mode1", {}).get("manifest", []):
            if ent.get("source") == "local_dcim_read_in_place" and ent.get("master_name"):
                names.append(ent["master_name"])
    else:
        for p in sorted(dcim.rglob("VID_*.insv")):
            info = parse_master_name(p.name)
            if info and "2025-12-21" <= info["date"] <= "2025-12-27" and p.stat().st_size > 0:
                names.append(p.name)
    out: list[ClipSource] = []
    for n in names:
        found = next(iter(sorted(dcim.rglob(n))), None)
        if found is None or found.stat().st_size == 0:
            log.warning("local master missing or empty, skipped: %s", n)
            continue
        info = parse_master_name(n)
        assert info is not None
        out.append(make_source(found, where="local_dcim", chapter_hint=hints.get(info["clip_key"])))
    return sorted(out, key=lambda s: s.clip_key)


# --------------------------------------------------------------------------------------------------
# 2. Resume ledger
# --------------------------------------------------------------------------------------------------
class Ledger:
    """Append-only JSONL: ``(clip_key, md5, pipeline_version)`` rows with ``event='clip_verified'`` mean "done".

    Each append is flushed and fsynced; a torn final line from a crash is ignored on read, so overnight runs can be
    killed at any instant and resumed.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def rows(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out = []
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # torn write
        return out

    def append(self, row: Mapping[str, Any]) -> None:
        rec = dict(row)
        rec.setdefault("ts", _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"))
        line = json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())

    def verified_row(self, clip_key: str, md5: str, pipeline_version: Optional[str] = None) -> Optional[dict[str, Any]]:
        pipeline_version = pipeline_version or PIPELINE_VERSION  # resolved at call time: a version bump invalidates rows
        hit = None
        for r in self.rows():
            if (r.get("event") == "clip_verified" and r.get("clip_key") == clip_key
                    and str(r.get("md5", "")).lower() == str(md5).lower() and r.get("pipeline_version") == pipeline_version):
                hit = r
        return hit

    def is_done(self, clip_key: str, md5: str, pipeline_version: Optional[str] = None) -> bool:
        return self.verified_row(clip_key, md5, pipeline_version) is not None

    def failure_count(self, clip_key: str, reason: str) -> int:
        return sum(1 for r in self.rows() if r.get("event") == "clip_failed" and r.get("clip_key") == clip_key
                   and r.get("reason") == reason)


# --------------------------------------------------------------------------------------------------
# 3. ffmpeg plumbing
# --------------------------------------------------------------------------------------------------
def fanout_sendcmd(cmd_text: str, target: str, n: int) -> str:
    """Duplicate each ``<t> <target> roll X;`` line for ``target0..target{n-1}`` (one per ``v360`` instance), time-sorted."""
    rows: list[tuple[float, int, str]] = []
    order = 0
    for line in cmd_text.splitlines():
        line = line.strip()
        if not line:
            continue
        t_s, _, rest = line.partition(" ")
        try:
            t = float(t_s)
        except ValueError:
            continue
        for k in range(n):
            rows.append((t, order, f"{t_s} {rest.replace(target, f'{target}{k}', 1)}"))
            order += 1
    rows.sort(key=lambda r: (r[0], r[1]))
    return "\n".join(r[2] for r in rows) + ("\n" if rows else "")


def roll_at(cmd_text: str, t: float) -> float:
    """Roll (deg) in force at time ``t`` according to a ``sendcmd`` file (0.0 if none)."""
    best = 0.0
    for line in cmd_text.splitlines():
        m = re.match(r"\s*([-\d.]+)\s+\S+\s+roll\s+([-\d.]+)\s*;", line)
        if m and float(m.group(1)) <= t + 1e-9:
            best = float(m.group(2))
    return best


def _ffpath(p: Path | str) -> str:
    """Escape a path for use as a filtergraph option value."""
    out = str(p)
    for ch in ("\\", ":", ",", "'", "[", "]", ";"):
        out = out.replace(ch, "\\" + ch)
    return out


def ffmpeg_yaw(yaw: float) -> float:
    """``v360`` only accepts yaw in [-180, 180]: map camera-relative 270 -> -90 (the index keeps 0/90/180/270)."""
    return ((float(yaw) + 180.0) % 360.0) - 180.0 if float(yaw) != 180.0 else 180.0


def _v360_flat(idx_name: str, *, yaw: float, w: int, h: int, h_fov: float, rorder: Optional[str] = None) -> str:
    yaw = ffmpeg_yaw(yaw)
    # rorder is opt-in. The crawler's extracts and index have never set it, and reframe.py sets rorder=rpy. Whether the two
    # levels side yaws differently is still open (decision D4, see the 1-frame check note on build_fanout4_extract_cmd).
    rorder_part = f":rorder={rorder}" if rorder else ""
    return (f"v360{idx_name}=input=dfisheye:ih_fov={LENS_FOV}:iv_fov={LENS_FOV}:output=flat:"
            f"h_fov={h_fov}:yaw={yaw}:w={w}:h={h}:interp=lanczos{rorder_part}")


def build_index_decode_cmd(
    src: Path, frames_dir: Path, flac_path: Optional[Path], *, hwaccel: Optional[str] = "videotoolbox",
    roll_cmd_path: Optional[Path] = None, has_audio: bool = True, fps: float = INDEX_FPS,
) -> list[str]:
    """One ffmpeg pass: hstack(1,0) -> [sendcmd] -> fps -> split=4 -> v360 flat @ yaw 0/90/180/270 -> JPEGs (+FLAC)."""
    chain = "[0:v:1][0:v:0]hstack[i];[i]fps=" + f"{fps}"
    if roll_cmd_path is not None:
        chain += f"[f];[f]sendcmd=f={_ffpath(roll_cmd_path)}"
    chain += ",split=4" + "".join(f"[s{k}]" for k in range(4)) + ";"
    chain += ";".join(
        f"[s{k}]" + _v360_flat(f"@lvl{k}" if roll_cmd_path is not None else "", yaw=yaw, w=FRAME_W, h=FRAME_H,
                               h_fov=INDEX_H_FOV) + f"[o{k}]"
        for k, yaw in enumerate(swi.YAWS)
    )
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-v", "error"]
    if hwaccel:
        cmd += ["-hwaccel", hwaccel]
    cmd += ["-i", str(src), "-filter_complex", chain]
    for k, yaw in enumerate(swi.YAWS):
        cmd += ["-map", f"[o{k}]", "-an", "-fps_mode", "passthrough", "-q:v", "4", "-start_number", "0",
                str(frames_dir / f"w%04d_y{yaw:03d}.jpg")]
    if has_audio and flac_path is not None:
        cmd += ["-map", "0:a:0", "-vn", "-ar", "48000", "-c:a", "flac", str(flac_path)]
    return cmd


def build_extract_cmd(
    src: Path, out: Path, *, t0: float, dur: float, yaw: float, hwaccel: Optional[str] = "videotoolbox",
    roll_cmd_path: Optional[Path] = None, has_audio: bool = True, bitrate_k: int = EXTRACT_BITRATE_K,
    vcodec: str = "hevc_videotoolbox",
) -> list[str]:
    """1080p flat view of ``[t0, t0+dur)`` at ``yaw`` (HEVC 6 Mbps by default)."""
    chain = "[0:v:1][0:v:0]hstack[i];[i]"
    if roll_cmd_path is not None:
        chain += f"sendcmd=f={_ffpath(roll_cmd_path)},"
    chain += _v360_flat("@lvl" if roll_cmd_path is not None else "", yaw=yaw, w=EXTRACT_W, h=EXTRACT_H,
                        h_fov=FLAT_H_FOV) + "[v]"
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-v", "error"]
    if hwaccel:
        cmd += ["-hwaccel", hwaccel]
    cmd += ["-ss", f"{t0:.3f}", "-t", f"{dur:.3f}", "-i", str(src), "-filter_complex", chain, "-map", "[v]"]
    if has_audio:
        cmd += ["-map", "0:a:0"]
    cmd += ["-c:v", vcodec, "-b:v", f"{bitrate_k}k"]
    if vcodec.startswith("hevc"):
        cmd += ["-tag:v", "hvc1"]
    if has_audio:
        cmd += ["-c:a", "aac", "-b:a", "192k"]
    cmd += ["-movflags", "+faststart", str(out)]
    return cmd


FANOUT4_YAWS: tuple[float, ...] = (0.0, 90.0, 180.0, 270.0)


def build_fanout4_extract_cmd(
    src: Path, outs: Sequence[Path], *, t0: float, dur: float, yaws: Sequence[float] = FANOUT4_YAWS,
    roll_cmd_path: Optional[Path] = None, rorder: Optional[str] = None, has_audio: bool = True,
    hwaccel: Optional[str] = "videotoolbox", vcodec: str = "hevc_videotoolbox", bitrate_k: int = EXTRACT_BITRATE_K,
) -> list[str]:
    """Single-decode 4-angle fan-out: ONE input decode, one ``hstack``, ``split=N``, N ``v360`` flat views -> N files.

    Same window ``[t0, t0+dur)`` for every output (no per-output ``trim``). ``roll_cmd_path`` must be a fan-out ``sendcmd``
    file (``fanout_sendcmd(text, "v360@lvl", N)``) so each ``v360@lvl{k}`` instance is levelled. ``rorder`` defaults to
    ``None``, which is the crawler's current geometry. The 1-frame check before unifying with reframe.py (``rorder=rpy``, D4):
    render one frame at yaw 90 and yaw 270 through this builder and through ``reframe._extract_flat_clip``, and compare them
    before changing the default. Always carries ``-nostdin``; call with ``stdin=DEVNULL``.
    """
    n = len(yaws)
    if n != len(outs) or not 1 <= n <= 8:
        raise ValueError(f"fan-out needs 1..8 yaws matching outs (got {n} yaws, {len(outs)} outputs)")
    chain = "[0:v:1][0:v:0]hstack[i];[i]"
    if roll_cmd_path is not None:
        chain += f"sendcmd=f={_ffpath(roll_cmd_path)},"
    chain += f"split={n}" + "".join(f"[s{k}]" for k in range(n)) + ";"
    chain += ";".join(
        f"[s{k}]" + _v360_flat(f"@lvl{k}" if roll_cmd_path is not None else "", yaw=yaw, w=EXTRACT_W, h=EXTRACT_H,
                               h_fov=FLAT_H_FOV, rorder=rorder) + f"[o{k}]"
        for k, yaw in enumerate(yaws)
    )
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-v", "error"]
    if hwaccel:
        cmd += ["-hwaccel", hwaccel]
    cmd += ["-ss", f"{t0:.3f}", "-t", f"{dur:.3f}", "-i", str(src), "-filter_complex", chain]
    for k, out in enumerate(outs):
        cmd += ["-map", f"[o{k}]"]
        if has_audio:
            cmd += ["-map", "0:a:0"]
        cmd += ["-c:v", vcodec, "-b:v", f"{bitrate_k}k"]
        if vcodec.startswith("hevc"):
            cmd += ["-tag:v", "hvc1"]
        if has_audio:
            cmd += ["-c:a", "aac", "-b:a", "192k"]
        cmd += ["-movflags", "+faststart", str(out)]
    return cmd


def probe_media(path: Path | str) -> dict[str, Any]:
    """Duration / dims / stream census via ffprobe (zeros on failure)."""
    info = {"duration": 0.0, "width": 0, "height": 0, "fps": 30.0, "n_video": 0, "has_audio": False}
    try:
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "format=duration:stream=codec_type,width,height,r_frame_rate", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=120, env=scrubbed_env(),
        )
        parsed = json.loads(res.stdout or "{}")
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return info
    try:
        info["duration"] = float((parsed.get("format") or {}).get("duration") or 0.0)
    except (TypeError, ValueError):
        pass
    for st in parsed.get("streams", []):
        if st.get("codec_type") == "video":
            info["n_video"] += 1
            if not info["width"]:
                info["width"], info["height"] = int(st.get("width") or 0), int(st.get("height") or 0)
                n, _, d = str(st.get("r_frame_rate") or "30/1").partition("/")
                with contextlib.suppress(ValueError, ZeroDivisionError):
                    info["fps"] = float(n) / float(d or 1)
        elif st.get("codec_type") == "audio":
            info["has_audio"] = True
    return info


def estimate_output_gb(duration_s: float, *, kept_fraction: float = 0.4, angles: float = 1.3) -> float:
    """Pessimistic disk estimate for one clip: HEVC extraction + frames + FLAC (+10% slack)."""
    video = duration_s * kept_fraction * angles * EXTRACT_BITRATE_K * 1000 / 8 / swi.GB
    frames = (duration_s / WINDOW_SEC) * 4 * 45_000 / swi.GB
    flac = duration_s * 0.12e6 / swi.GB
    return round((video + frames + flac) * 1.1, 4)


# --------------------------------------------------------------------------------------------------
# 4. Cheap local signals
# --------------------------------------------------------------------------------------------------
@dataclass
class KeepPolicy:
    music_min: float = 0.48
    speech_snr_min_db: float = 12.0
    motion_peak: float = 0.35
    novelty_min: float = 0.35
    fire_min: float = 0.02
    night_luma: float = 40.0
    riding_speed: float = 0.15


def _face_count_default(frame_bgr: np.ndarray) -> int:
    try:
        from vidx.m03_intel.multimodal_enrichment import _detect_faces_and_smile_proxy

        return int(_detect_faces_and_smile_proxy(frame_bgr)[0])
    except Exception:  # noqa: BLE001 - signal is optional; absence must not break the crawl
        return 0


def _audio_default(flac: Path, t0: float, t1: float) -> dict[str, Any]:
    try:
        from vidx.m03_intel.multimodal_enrichment import analyze_audio_forensics

        return analyze_audio_forensics(flac, t0, t1)
    except Exception:  # noqa: BLE001
        return {}


def frame_stats(img_bgr: np.ndarray, prev_gray: Optional[np.ndarray], prev_hist: Optional[np.ndarray]) -> dict[str, Any]:
    """Per-frame cheap metrics. Returns the state (``gray``, ``hist``) needed for the next frame of the same yaw."""
    import cv2

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    luma = float(gray.mean())
    clip_lo = float((gray <= 5).mean())
    clip_hi = float((gray >= 250).mean())
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    novelty = 0.0
    motion = 0.0
    if prev_gray is not None and prev_gray.shape == gray.shape:
        motion = float(np.clip(np.abs(gray.astype(np.int16) - prev_gray.astype(np.int16)).mean() / 40.0, 0.0, 1.0))
    if prev_hist is not None:
        novelty = float(np.clip(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA) * 1.5, 0.0, 1.0))
    # fire: bright, saturated, red/orange pixels (hue 0-25) — only meaningful in a dark scene
    fire_mask = ((hsv[..., 0] <= 25) & (hsv[..., 1] >= 150) & (hsv[..., 2] >= 200))
    fire = float(fire_mask.mean())
    return {"lap_var": lap_var, "clarity": swi.clarity_from_laplacian(lap_var), "luma": luma, "clip_lo": clip_lo,
            "clip_hi": clip_hi, "motion": motion, "novelty": novelty, "fire": fire, "gray": gray, "hist": hist}


def relative_peak_mask(values: Sequence[float], floor: float) -> list[bool]:
    """Peaks of a per-window signal: at/above ``floor``, in the clip's top quartile, and strictly above the clip median
    (so a saturated / constant signal yields no peaks instead of "everything")."""
    vals = [float(v) for v in values]
    if len(vals) < 4:
        return [v >= floor for v in vals]
    q75, med = float(np.percentile(vals, 75)), float(np.median(vals))
    thr = max(floor, q75)
    return [v >= thr and v > med for v in vals]


def score_windows(
    clip: ClipSource,
    frames_root: Path,
    frame_rel_prefix: str,
    n_windows: int,
    duration: float,
    *,
    flac: Optional[Path],
    master_meta: Mapping[str, Any],
    roll_cmd_text: str = "",
    policy: KeepPolicy = KeepPolicy(),
    face_fn: Callable[[np.ndarray], int] = _face_count_default,
    audio_fn: Callable[[Path, float, float], dict[str, Any]] = _audio_default,
    audio_segment_sec: float = 10.0,
    chapter_hint: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Turn the decoded frames (+FLAC) into schema-complete windows with cheap-signal annotations.

    Frame ``w{idx:04d}_y{yaw:03d}.jpg`` represents window ``[idx*2, idx*2+2)`` (the last one is clipped to the clip end).
    Extra, non-schema bookkeeping lives under ``window["signals"]`` (faces/motion/novelty/fire/keep reasons).
    """
    import cv2

    start = _dt.datetime.fromisoformat(clip.wall_clock_start)
    audio_cache: dict[int, dict[str, Any]] = {}

    def audio_for(t0: float, t1: float) -> dict[str, Any]:
        if flac is None:
            return {}
        seg = int(t0 // audio_segment_sec)
        if seg not in audio_cache:
            a0 = seg * audio_segment_sec
            audio_cache[seg] = audio_fn(flac, a0, min(duration, a0 + audio_segment_sec)) or {}
        return audio_cache[seg]

    prev: dict[int, tuple[Optional[np.ndarray], Optional[np.ndarray]]] = {y: (None, None) for y in swi.YAWS}
    windows: list[dict[str, Any]] = []
    ctx: list[dict[str, Any]] = []
    for idx in range(n_windows):
        t0 = idx * WINDOW_SEC
        t1 = min(t0 + WINDOW_SEC, duration)
        win = swi.blank_window(clip.clip_key, idx, t0, t1)
        w_clock = (start + _dt.timedelta(seconds=t0)).isoformat()
        win["wall_clock"] = w_clock
        win["chapter_hint"] = chapter_hint
        win["master"] = {**win["master"], **master_meta}
        per_dir: dict[int, dict[str, Any]] = {}
        for d in win["directions"]:
            yaw = d["yaw"]
            fpath = frames_root / f"w{idx:04d}_y{yaw:03d}.jpg"
            img = cv2.imread(str(fpath)) if fpath.exists() else None
            if img is None:
                d["usable"] = False
                continue
            st = frame_stats(img, *prev[yaw])
            prev[yaw] = (st.pop("gray"), st.pop("hist"))
            faces = int(face_fn(img))
            per_dir[yaw] = {**st, "faces": faces}
            d["frame"] = f"{frame_rel_prefix}/w{idx:04d}_y{yaw:03d}.jpg"
            d["lap_var"] = round(st["lap_var"], 2)
            d["clarity"] = st["clarity"]
            d["exposure"] = {"luma": round(st["luma"], 2), "clip_lo": round(st["clip_lo"], 4),
                             "clip_hi": round(st["clip_hi"], 4)}
            d["roll_deg"] = round(roll_at(roll_cmd_text, t0), 2)
            blank = st["lap_var"] < swi._MIN_USABLE_LAP_VAR or st["luma"] < swi._MIN_USABLE_LUMA
            d["usable"] = not blank
            if blank:
                d["role"], d["role_conf"] = "unusable", 0.9
            d["tags"]["faces"] = faces
            d["tags"]["people_count"] = faces  # lower bound until the VLM answers
            if faces:
                d["tags"]["subjects"] = ["people"]
            if st["luma"] < policy.night_luma:
                d["tags"]["time_of_day"] = "night"
        usable = {y: s for y, s in per_dir.items() if next(dd for dd in win["directions"] if dd["yaw"] == y)["usable"]}

        # audio (10 s segment analysis shared by its windows)
        a = audio_for(t0, t1)
        laugh = [p for p in a.get("laughter_or_exclamation_peaks", []) if t0 <= float(p.get("t_sec", -1)) < t1 + 1e-9]
        snr = a.get("speech_band_snr_db")
        music = float(a.get("prebaked_music_tonality_score", 0.0) or 0.0)
        wind = a.get("wind_rumble_ratio")
        win["audio"] = {
            "speech_snr_db": None if snr is None else float(snr),
            "wind_ratio": None if wind is None else float(wind),
            "music_score": round(music, 4),
            "laughter_peaks": [round(float(p["t_sec"]), 2) for p in laugh],
            "breath_cuts": [round(float(c), 2) for c in a.get("clean_breath_cut_points_sec", []) if t0 <= float(c) < t1],
        }

        # visual aggregates over usable directions
        motion = max((s["motion"] for s in usable.values()), default=0.0)
        novelty = max((s["novelty"] for s in usable.values()), default=0.0)
        faces_max = max((s["faces"] for s in usable.values()), default=0)
        faces_dirs = sum(1 for s in usable.values() if s["faces"] > 0)
        night = any(s["luma"] < policy.night_luma for s in usable.values())
        fire = max((s["fire"] for s in usable.values()), default=0.0) if night else 0.0
        win["motion"] = {
            "speed": round(motion, 4), "turn": 0.0,
            "pacing_tier": "rapid_montage" if motion >= 0.42 else ("serene_linger" if motion <= 0.16 else "narrative_cruise"),
        }
        visual = swi._clip01(0.45 * motion + 0.25 * min(faces_max, 3) / 3.0 + 0.15 * novelty + 0.15 * min(fire / 0.05, 1.0))
        audio_a = swi._clip01(0.5 * music + 0.4 * (1.0 if laugh else 0.0) + 0.1 * swi._clip01(((a.get("rms_db") or -60.0) + 50.0) / 40.0))
        speech_a = swi._clip01(((snr if snr is not None else 0.0) - 6.0) / 24.0)
        win["arousal"] = {"visual": round(visual, 4), "audio": round(audio_a, 4), "speech": round(speech_a, 4),
                          "combined": swi.combine_arousal(visual, audio_a, speech_a)}

        def dir_score(yaw: int, _u: dict = usable) -> float:
            s = _u[yaw]
            return (0.35 * min(s["faces"], 2) / 2.0 + 0.25 * s["clarity"] + 0.20 * min(s["fire"] / 0.05, 1.0)
                    + 0.20 * s["motion"])

        ranked = sorted(usable, key=lambda y: (-dir_score(y), y))
        win["best_yaw"] = ranked[0] if ranked else 0
        win["signals"] = {
            "faces_max": faces_max, "faces_dirs": faces_dirs, "novelty": round(novelty, 4), "fire": round(fire, 4),
            "keep_reasons": [], "extract_yaws": [], "direction_scores": {str(y): round(dir_score(y), 4) for y in ranked},
        }
        ctx.append({"laugh": bool(laugh), "snr": snr, "music": music, "ranked": ranked, "dir_score": dir_score})
        windows.append(win)

    # Second pass: "peaks" are relative to this clip (a 2 s frame difference saturates on any riding footage, so an
    # absolute threshold would keep everything).
    motion_peak = relative_peak_mask([w["motion"]["speed"] for w in windows], policy.motion_peak)
    novelty_peak = relative_peak_mask([w["signals"]["novelty"] for w in windows], policy.novelty_min)
    for i, (win, c) in enumerate(zip(windows, ctx)):
        sig = win["signals"]
        reasons = []
        if sig["faces_max"] >= 1:
            reasons.append("people")
        if motion_peak[i]:
            reasons.append("motion_peak")
        if c["laugh"]:
            reasons.append("laughter")
        if c["music"] >= policy.music_min:
            reasons.append("music")
        if c["snr"] is not None and c["snr"] >= policy.speech_snr_min_db:
            reasons.append("speech")
        if novelty_peak[i]:
            reasons.append("novelty")
        if sig["fire"] >= policy.fire_min:
            reasons.append("fire")
        ranked, dir_score = c["ranked"], c["dir_score"]
        chosen: list[int] = []
        if reasons and ranked:
            chosen = [ranked[0]]
            multi = sig["faces_dirs"] >= 2 or c["music"] >= policy.music_min or c["laugh"]
            if multi and len(ranked) > 1 and dir_score(ranked[1]) >= 0.5 * dir_score(ranked[0]):
                chosen.append(ranked[1])
        sig["keep_reasons"], sig["extract_yaws"] = reasons, sorted(chosen)
    return windows


# --------------------------------------------------------------------------------------------------
# 5. Greedy extraction planning + GPU queue policy
# --------------------------------------------------------------------------------------------------
@dataclass
class Segment:
    yaw: int
    first_idx: int
    last_idx: int
    t0: float
    t1: float

    @property
    def dur(self) -> float:
        return self.t1 - self.t0


def plan_segments(windows: Sequence[Mapping[str, Any]]) -> list[Segment]:
    """Merge adjacent windows that selected the same yaw into one encode each (fewer ffmpeg launches)."""
    segs: list[Segment] = []
    open_by_yaw: dict[int, Segment] = {}
    for w in windows:
        idx = swi.parse_window_id(w["window_id"])[2]
        chosen = set(w.get("signals", {}).get("extract_yaws", []))
        for yaw in list(open_by_yaw):
            if yaw not in chosen:
                segs.append(open_by_yaw.pop(yaw))
        for yaw in sorted(chosen):
            cur = open_by_yaw.get(yaw)
            if cur is not None and cur.last_idx == idx - 1:
                cur.last_idx, cur.t1 = idx, float(w["t1"])
            else:
                if cur is not None:
                    segs.append(cur)
                open_by_yaw[yaw] = Segment(yaw, idx, idx, float(w["t0"]), float(w["t1"]))
    segs.extend(open_by_yaw.values())
    return sorted(segs, key=lambda s: (s.first_idx, s.yaw))


def is_dense_period(wall_clock: Optional[str]) -> bool:
    """Fable's always-dense windows: all of Dec 24, and Dec 25 16:30 -> Dec 26 15:00 (camera local time)."""
    if not wall_clock:
        return False
    t = _dt.datetime.fromisoformat(wall_clock)
    if t.date() == _dt.date(2025, 12, 24):
        return True
    return _dt.datetime(2025, 12, 25, 16, 30, tzinfo=IST) <= t.astimezone(IST) <= _dt.datetime(2025, 12, 26, 15, 0, tzinfo=IST)


def vlm_yaws_for_window(win: Mapping[str, Any], policy: KeepPolicy = KeepPolicy()) -> tuple[list[int], int]:
    """Which directions go to the VLM queue, and at what priority.

    Dense (always-dense period, >=2 people, music, laughter, novelty spike, night fire): all usable directions.
    Riding: one angle per 4 s (every other window). Stopped / walking: the best two angles.
    """
    usable = [d["yaw"] for d in win["directions"] if d["usable"]]
    if not usable:
        return [], 0
    sig = win.get("signals", {})
    scores = sig.get("direction_scores", {})
    ranked = sorted(usable, key=lambda y: (-float(scores.get(str(y), 0.0)), y))
    trigger = (is_dense_period(win.get("wall_clock")) or sig.get("faces_max", 0) >= 2
               or float(win["audio"]["music_score"]) >= policy.music_min or bool(win["audio"]["laughter_peaks"])
               or sig.get("novelty", 0.0) >= policy.novelty_min or sig.get("fire", 0.0) >= policy.fire_min)
    if trigger:
        return sorted(usable), 2
    idx = swi.parse_window_id(win["window_id"])[2]
    if float(win["motion"]["speed"]) >= policy.riding_speed:
        return ([ranked[0]] if idx % 2 == 0 else []), 0
    return sorted(ranked[:2]), 1


# --------------------------------------------------------------------------------------------------
# 6. The crawler
# --------------------------------------------------------------------------------------------------
@dataclass
class ClipResult:
    clip_key: str
    status: str  # verified | skipped_done | skipped_unsupported | failed
    md5: Optional[str] = None
    windows: int = 0
    kept_windows: int = 0
    outputs: list[str] = field(default_factory=list)
    reason: str = ""
    purged: bool = False

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CrawlerConfig:
    project_dir: Path
    scratch_root: Optional[Path] = None
    min_free_gb: float = 10.0
    hwaccel: Optional[str] = "videotoolbox"
    vcodec: str = "hevc_videotoolbox"
    bitrate_k: int = EXTRACT_BITRATE_K
    policy: KeepPolicy = field(default_factory=KeepPolicy)
    watchdog_interval_s: float = 30.0
    ffmpeg_timeout_s: float = 3 * 3600.0
    # v1.0 hardware profile. With a profile, hwaccel / extract codec ladder / ingest_workers / scratch cap come from it.
    # With None, every value is exactly the v0.9 default and no behaviour changes.
    profile: Optional[HardwareProfile] = None
    ingest_workers: Optional[int] = None   # None = profile.ingest_workers, or 1 without a profile
    max_scratch_gb: Optional[float] = None  # None = profile.max_prefetch_gb, or DiskGuard's 5 GB default


# Per-clip scratch headroom used to decide how many clips may be processed at once: master + outputs, pessimistic.
_PER_CLIP_HEADROOM_FACTOR = 2.0


def _serialized(fn: Callable[..., Any], lock: threading.Lock) -> Callable[..., Any]:
    """Wrap a callable so only one thread runs it at a time (Apple Vision thread safety is unverified)."""
    def call(*args: Any, **kwargs: Any) -> Any:
        with lock:
            return fn(*args, **kwargs)
    return call


class RollingBatchCrawler:
    def __init__(
        self,
        config: CrawlerConfig,
        *,
        guard: Optional[DiskGuard] = None,
        runner: Optional[Callable[[Sequence[str]], None]] = None,
        face_fn: Callable[[np.ndarray], int] = _face_count_default,
        audio_fn: Callable[[Path, float, float], dict[str, Any]] = _audio_default,
        probe_fn: Callable[[Path | str], dict[str, Any]] = probe_media,
        roll_fn: Optional[Callable[[Path, Path, float, float], Optional[dict[str, Any]]]] = None,
        chapter_hints: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.cfg = config
        self.paths = CrawlerPaths(config.project_dir)
        profile = config.profile
        self.hwaccel: Optional[str] = profile.hwaccel if profile is not None else config.hwaccel
        self.vcodec: str = profile.extract_vcodec if profile is not None else config.vcodec
        self.vcodec_fallbacks: tuple[str, ...] = tuple(profile.extract_vcodec_fallbacks) if profile is not None else ()
        requested = config.ingest_workers if config.ingest_workers is not None else (
            profile.ingest_workers if profile is not None else 1)
        self.ingest_workers = max(1, int(requested))
        max_scratch = config.max_scratch_gb if config.max_scratch_gb is not None else (
            profile.max_prefetch_gb if profile is not None and profile.max_prefetch_gb > 0 else 5.0)
        self.guard = guard or DiskGuard(min_free_gb=config.min_free_gb, scratch_root=config.scratch_root,
                                        max_scratch_gb=max_scratch)
        self.ledger = Ledger(self.paths.ledger_path)
        self._runner = runner or self._run_subprocess
        # Thread safety for the ingest pool: one SQLite writer at a time, one Vision call at a time, results list guarded.
        self._db_lock = threading.Lock()
        self._vision_lock = threading.Lock()
        self._results_lock = threading.Lock()
        self._face_fn = _serialized(face_fn, self._vision_lock)
        self._audio_fn, self._probe_fn = audio_fn, probe_fn
        self._roll_fn = roll_fn or self._roll_default
        self.chapter_hints = dict(chapter_hints or {})
        self.results: list[ClipResult] = []
        self.effective_ingest_workers = 1

    # -- subprocess / IMU -----------------------------------------------------------------------
    def _run_subprocess(self, cmd: Sequence[str]) -> None:
        res = subprocess.run(list(cmd), capture_output=True, text=True, env=scrubbed_env(), stdin=subprocess.DEVNULL,
                             timeout=self.cfg.ffmpeg_timeout_s)
        if res.returncode != 0:
            raise CrawlerError(f"{cmd[0]} failed ({res.returncode}): {res.stderr.strip()[-600:]}")

    def _run(self, cmd: Sequence[str]) -> None:
        self.guard.check_floor()  # before every ffmpeg launch
        if self.guard.breached.is_set():
            raise DiskFloorError("watchdog reported free space below the floor")
        self._runner(cmd)

    @staticmethod
    def _roll_default(src: Path, out_cmd: Path, duration: float, start_sec: float) -> Optional[dict[str, Any]]:
        """Phase-1B gyro roll (graceful: returns ``None`` -> no ``sendcmd`` if ``imu_gyro`` is unavailable)."""
        try:
            from vidx.m01_reframe.imu_gyro import write_gyro_roll_sendcmd
        except Exception:  # noqa: BLE001 - Phase 1B may not have landed yet
            return None
        try:
            return write_gyro_roll_sendcmd(src, out_cmd, duration_sec=duration, start_sec=start_sec)
        except Exception as exc:  # noqa: BLE001
            log.warning("gyro roll failed for %s (%s); extracting level", src.name, exc)
            return None

    # -- one clip -------------------------------------------------------------------------------
    def process_clip(self, clip: ClipSource, *, purge_scratch: bool = False) -> ClipResult:
        res = self._process(clip, purge_scratch=purge_scratch)
        with self._results_lock:
            self.results.append(res)
        return res

    def _fail(self, clip: ClipSource, md5: Optional[str], reason: str) -> ClipResult:
        self.ledger.append({"event": "clip_failed", "clip_key": clip.clip_key, "md5": md5, "reason": reason.split(":")[0],
                            "detail": reason[:500], "pipeline_version": PIPELINE_VERSION})
        return ClipResult(clip.clip_key, "failed", md5, reason=reason)

    def _process(self, clip: ClipSource, *, purge_scratch: bool) -> ClipResult:
        if purge_scratch and clip.where != "drive_scratch":
            raise CrawlerError("refusing to purge a master that is not a drive_scratch download")
        if not clip.path.exists():
            return self._fail(clip, None, "missing_source")
        clip_t0 = time.perf_counter()
        self.guard.check_floor()
        t_md5 = time.perf_counter()
        md5 = swi.md5_file(clip.path)
        timings: dict[str, float] = {"md5_sec": round(time.perf_counter() - t_md5, 3)}
        if clip.expected_md5 and md5.lower() != clip.expected_md5.lower():
            return self._fail(clip, md5, "md5_mismatch")

        done = self.ledger.verified_row(clip.clip_key, md5)
        if done is not None:
            purged = False
            if purge_scratch:
                purged = self._purge(clip, md5, [Path(p) for p in done.get("verified_outputs", [])],
                                     require_outputs=bool(done.get("verified_outputs")))
            return ClipResult(clip.clip_key, "skipped_done", md5, done.get("windows", 0), done.get("kept_windows", 0),
                              list(done.get("outputs", [])), purged=purged)
        if clip.source_kind != "insv":
            self.ledger.append({"event": "clip_skipped", "clip_key": clip.clip_key, "md5": md5, "reason": "unsupported_single_lens",
                                "pipeline_version": PIPELINE_VERSION})
            return ClipResult(clip.clip_key, "skipped_unsupported", md5, reason="single-lens mp4 has no 4-direction decode")

        info = self._probe_fn(clip.path)
        duration = float(info.get("duration") or 0.0)
        if duration <= 0.0 or int(info.get("n_video", 0)) < 2:
            return self._fail(clip, md5, "unreadable_or_not_dual_stream")
        has_audio = bool(info.get("has_audio"))

        est = estimate_output_gb(duration)
        self.guard.admit(0.0, est)  # master is already on disk (in place or scratch): only outputs add bytes

        created: list[Path] = []
        try:
            return self._process_inner(clip, md5, info, duration, has_audio, purge_scratch, created, timings, clip_t0)
        except DiskFloorError:
            raise
        except Exception as exc:  # noqa: BLE001 - one bad clip must not stop an overnight run
            for p in created:
                with contextlib.suppress(OSError):
                    p.unlink()
            log.exception("clip %s failed", clip.clip_key)
            return self._fail(clip, md5, f"exception: {type(exc).__name__}: {exc}")

    def _process_inner(self, clip: ClipSource, md5: str, info: Mapping[str, Any], duration: float, has_audio: bool,
                       purge_scratch: bool, created: list[Path], timings: dict[str, float], clip_t0: float) -> ClipResult:
        P = self.paths
        frames_root = P.frames_dir / clip.clip_key
        if frames_root.exists():
            shutil.rmtree(frames_root)  # ours (03_intel/frames), never the master
        frames_root.mkdir(parents=True, exist_ok=True)
        P.flac_dir.mkdir(parents=True, exist_ok=True)
        P.cmd_dir.mkdir(parents=True, exist_ok=True)
        P.flat_dir.mkdir(parents=True, exist_ok=True)
        flac = P.flac_dir / f"{clip.clip_key}.flac" if has_audio else None

        # IMU roll (graceful) -> fan out to the 4 v360 instances
        full_cmd = P.cmd_dir / f"{clip.clip_key}.cmd"
        roll_meta = self._roll_fn(clip.path, full_cmd, duration, 0.0)
        roll_text = ""
        idx_cmd: Optional[Path] = None
        if roll_meta and full_cmd.exists():
            roll_text = full_cmd.read_text(encoding="utf-8")
            idx_cmd = P.cmd_dir / f"{clip.clip_key}.idx4.cmd"
            idx_cmd.write_text(fanout_sendcmd(roll_text, "v360@lvl", 4), encoding="utf-8")

        # 1. index decode
        t_stage = time.perf_counter()
        self._run(build_index_decode_cmd(clip.path, frames_root, flac, hwaccel=self.hwaccel,
                                         roll_cmd_path=idx_cmd, has_audio=has_audio))
        timings["index_sec"] = round(time.perf_counter() - t_stage, 3)
        n_frames = len(list(frames_root.glob("w*_y000.jpg")))
        n_windows = n_frames
        while n_windows > 1 and duration - (n_windows - 1) * WINDOW_SEC < MIN_TAIL_WINDOW_SEC:
            n_windows -= 1
        if n_windows < 1:
            raise CrawlerError("index decode produced no frames")

        master_meta = {
            "file": clip.path.name, "source_kind": clip.source_kind,
            "where": "local_dcim" if clip.where == "local_dcim" else "drive:scratch", "md5": md5,
            "fps": round(float(info.get("fps") or 30.0), 3), "lens_px": int(info.get("width") or 0),
            "has_imu": _has_imu(clip.path), "hstack": "1-0",
        }
        t_stage = time.perf_counter()
        windows = score_windows(
            clip, frames_root, f"frames/{clip.clip_key}", n_windows, duration, flac=flac, master_meta=master_meta,
            roll_cmd_text=roll_text, policy=self.cfg.policy, face_fn=self._face_fn, audio_fn=self._audio_fn,
            chapter_hint=clip.chapter_hint or self.chapter_hints.get(clip.clip_key),
        )
        timings["score_sec"] = round(time.perf_counter() - t_stage, 3)
        for w in windows:
            w["extract"] = {"status": "planned" if w["signals"]["extract_yaws"] else "skipped", "path": None,
                            "yaws": list(w["signals"]["extract_yaws"])}
            w["provenance"] = {**w["provenance"], "pipeline": PIPELINE_VERSION}
        self._persist(clip.clip_key, windows)  # index is durable before any (long) extraction

        # 2. greedy extraction
        t_stage = time.perf_counter()
        segments = plan_segments(windows)
        outputs: list[Path] = []
        seg_out: dict[tuple[int, int], str] = {}
        for seg in segments:
            out = P.flat_dir / f"{clip.clip_key}_w{seg.first_idx:04d}-{seg.last_idx:04d}_y{seg.yaw:03d}.mp4"
            seg_cmd: Optional[Path] = None
            if roll_meta:
                seg_cmd = P.cmd_dir / f"{clip.clip_key}_w{seg.first_idx:04d}_y{seg.yaw:03d}.cmd"
                seg_meta = self._roll_fn(clip.path, seg_cmd, duration, seg.t0)
                seg_cmd = seg_cmd if seg_meta and seg_cmd.exists() else None
            created.append(out)
            self._run_extract(
                lambda hw, vc, seg=seg, out=out, seg_cmd=seg_cmd: build_extract_cmd(
                    clip.path, out, t0=seg.t0, dur=seg.dur, yaw=seg.yaw, hwaccel=hw, roll_cmd_path=seg_cmd,
                    has_audio=has_audio, bitrate_k=self.cfg.bitrate_k, vcodec=vc),
                out,
            )
            self._verify_output(out, seg.dur)
            outputs.append(out)
            for i in range(seg.first_idx, seg.last_idx + 1):
                seg_out[(i, seg.yaw)] = str(out.relative_to(P.project_dir))
        timings["extract_sec"] = round(time.perf_counter() - t_stage, 3)
        for w in windows:
            idx = swi.parse_window_id(w["window_id"])[2]
            yaws = w["extract"]["yaws"]
            if yaws:
                w["extract"] = {"status": "kept", "yaws": yaws, "path": seg_out.get((idx, yaws[0]))}
        self._persist(clip.clip_key, windows)

        # 3. verify + GPU queue + ledger
        with swi.connect(P.db_path, readonly=True) as con:
            n_db = con.execute("SELECT COUNT(*) FROM windows WHERE clip_key = ?", (clip.clip_key,)).fetchone()[0]
        if n_db != len(windows):
            raise CrawlerError(f"window count mismatch: db={n_db} expected={len(windows)}")
        self._enqueue_gpu(clip.clip_key, windows, flac)
        verified_outputs = [*outputs, *([flac] if flac is not None and flac.exists() else [])]
        kept = sum(1 for w in windows if w["extract"]["status"] == "kept")
        # Per-stage timers (v1.0): download vs compute can be separated per clip. total_sec is ingest only; the purge
        # time is on the scratch_purged row (purge_sec), which is written after this row.
        timings["total_sec"] = round(time.perf_counter() - clip_t0, 3)
        self.ledger.append({
            "event": "clip_verified", "clip_key": clip.clip_key, "md5": md5, "pipeline_version": PIPELINE_VERSION,
            "mode": "local_dcim_mode1" if clip.where == "local_dcim" else "remote_drive_batch",
            "source": str(clip.path), "duration_s": round(duration, 3), "windows": len(windows), "kept_windows": kept,
            "outputs": [str(o.relative_to(P.project_dir)) for o in outputs],
            "verified_outputs": [str(o) for o in verified_outputs], "roll_source": (roll_meta or {}).get("source", "none"),
            "md5_sec": timings.get("md5_sec"), "index_sec": timings.get("index_sec"), "score_sec": timings.get("score_sec"),
            "extract_sec": timings.get("extract_sec"), "total_sec": timings["total_sec"],
        })
        res = ClipResult(clip.clip_key, "verified", md5, len(windows), kept, [str(o.relative_to(P.project_dir)) for o in outputs])
        if purge_scratch:
            res.purged = self._purge(clip, md5, verified_outputs, require_outputs=bool(verified_outputs))
        return res

    # -- helpers --------------------------------------------------------------------------------
    def _run_extract(self, build: Callable[[Optional[str], str], list[str]], out: Path) -> None:
        """Run one extract. With a hardware profile, a non-zero exit retries down its codec ladder, then software.

        Without a profile there is exactly one attempt with the configured hwaccel and vcodec, as in v0.9.
        """
        attempts: list[tuple[Optional[str], str]] = [(self.hwaccel, self.vcodec)]
        if self.cfg.profile is not None:
            attempts += [(self.hwaccel, c) for c in self.vcodec_fallbacks]
            attempts.append((None, "libx264"))
        attempts = list(dict.fromkeys(attempts))  # de-duplicate, keep order
        for i, (hw, vc) in enumerate(attempts):
            try:
                self._run(build(hw, vc))
                return
            except CrawlerError as exc:
                if i == len(attempts) - 1:
                    raise
                log.warning("extract %s failed with hwaccel=%s vcodec=%s (%s); trying the next profile codec",
                            out.name, hw, vc, str(exc)[:160])
                with contextlib.suppress(OSError):
                    out.unlink()

    def _persist(self, clip_key: str, windows: list[dict[str, Any]]) -> None:
        swi.write_clip_jsonl(self.paths.jsonl_dir, clip_key, windows)
        with self._db_lock:
            swi.upsert_windows(self.paths.db_path, windows, replace_clips=True)

    def _verify_output(self, out: Path, expected_dur: float) -> None:
        if not out.exists():
            raise CrawlerError(f"missing output {out.name}")
        info = self._probe_fn(out)
        dur = float(info.get("duration") or 0.0)
        if dur <= 0.0 or abs(dur - expected_dur) > 1.0 + 0.1 * expected_dur:
            raise CrawlerError(f"{out.name}: duration {dur:.2f}s vs expected {expected_dur:.2f}s")
        if int(info.get("height") or 0) != EXTRACT_H:
            raise CrawlerError(f"{out.name}: height {info.get('height')} != {EXTRACT_H}")

    def _enqueue_gpu(self, clip_key: str, windows: Sequence[Mapping[str, Any]], flac: Optional[Path]) -> None:
        db = self.paths.db_path
        with self._db_lock:
            for w in windows:
                yaws, prio = vlm_yaws_for_window(w, self.cfg.policy)
                for d in w["directions"]:
                    if d["yaw"] in yaws and d["frame"]:
                        swi.enqueue_gpu_task(db, clip_key=clip_key, kind="vlm_frame", path=d["frame"], window_id=w["window_id"],
                                             yaw=d["yaw"], priority=prio)
            if flac is not None and flac.exists():
                swi.enqueue_gpu_task(db, clip_key=clip_key, kind="whisper_flac",
                                     path=str(flac.relative_to(self.paths.intel_dir)), priority=1)

    def _purge(self, clip: ClipSource, md5: str, outputs: Sequence[Path], *, require_outputs: bool) -> bool:
        """Purge ONLY the scratch master (never DCIM / Drive) after the ledger row is durable."""
        t_purge = time.perf_counter()
        try:
            self.guard.safe_purge(clip.path, expected_md5=md5, verified_outputs=outputs, require_outputs=require_outputs)
        except PurgeRefusedError as exc:
            log.error("purge refused for %s: %s", clip.path, exc)
            self.ledger.append({"event": "purge_refused", "clip_key": clip.clip_key, "md5": md5, "detail": str(exc)[:300],
                                "pipeline_version": PIPELINE_VERSION})
            return False
        self.ledger.append({"event": "scratch_purged", "clip_key": clip.clip_key, "md5": md5, "pipeline_version": PIPELINE_VERSION,
                            "purge_sec": round(time.perf_counter() - t_purge, 3)})
        return True

    # -- batch drivers --------------------------------------------------------------------------
    def _effective_workers(self, clips: Sequence[ClipSource]) -> int:
        """Clips processed at once. Falls back to 1 unless the free space above the floor covers every concurrent clip.

        Each concurrent clip is assumed to need ``_PER_CLIP_HEADROOM_FACTOR`` x its master size (master plus outputs).
        """
        requested = self.ingest_workers
        if requested <= 1 or len(clips) <= 1:
            return 1
        largest = max((c.size_gb for c in clips), default=0.0)
        if largest <= 0.0:
            return 1
        headroom = self.guard.free_gb() - self.guard.min_free_gb
        fit = int(max(0.0, headroom) // (_PER_CLIP_HEADROOM_FACTOR * largest))
        workers = max(1, min(requested, fit))
        if workers < requested:
            log.warning("ingest_workers clamped %d -> %d: %.1f GB above the floor cannot hold %d concurrent %.1f GB masters",
                        requested, workers, headroom, requested, largest)
        return workers

    def _batch(self, clips: Sequence[ClipSource], *, purge_scratch: bool) -> list[ClipResult]:
        self.guard.start_watchdog(self.cfg.watchdog_interval_s)
        try:
            workers = self._effective_workers(clips)
            self.effective_ingest_workers = workers
            if workers <= 1:
                return [self.process_clip(c, purge_scratch=purge_scratch) for c in clips]
            log.info("ingest pool: %d workers for %d clips", workers, len(clips))
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="vidx-ingest") as pool:
                futures = [pool.submit(self.process_clip, c, purge_scratch=purge_scratch) for c in clips]
                try:
                    # Results come back in input order. A DiskFloorError cancels the queued clips; running ones finish.
                    return [f.result() for f in futures]
                except BaseException:
                    for f in futures:
                        f.cancel()
                    raise
        finally:
            self.guard.stop_watchdog()

    def run_local_dcim_mode1(self, clips: Sequence[ClipSource]) -> list[ClipResult]:
        """Read DCIM masters in place: 0 GB scratch copied, nothing purged."""
        for c in clips:
            if c.where != "local_dcim":
                raise ValueError(f"{c.path} is not a local_dcim source")
        return self._batch(clips, purge_scratch=False)

    def run_remote_drive_batch(self, clips: Sequence[ClipSource]) -> list[ClipResult]:
        """Process pre-downloaded scratch masters (md5 checked against Drive), purging each after verification."""
        root = self.guard.scratch_root
        if root is None:
            raise ValueError("remote_drive_batch requires a scratch_root")
        for c in clips:
            if c.where != "drive_scratch":
                raise ValueError(f"{c.path} is not a drive_scratch source")
            if not c.expected_md5:
                raise ValueError(f"{c.path.name}: remote batches need Drive's md5Checksum")
            if root != c.path.resolve() and root not in c.path.resolve().parents:
                raise ValueError(f"{c.path} is not under scratch_root {root}")
        return self._batch(clips, purge_scratch=True)


def _has_imu(path: Path) -> Optional[bool]:
    try:
        from vidx.m01_reframe.stabilize import parse_insta360_trailer_directory

        return 0x0300 in parse_insta360_trailer_directory(path)
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------------------------------
# 7. Public entry point + CLI
# --------------------------------------------------------------------------------------------------
def crawl(
    mode: str,
    project_dir: Path | str,
    *,
    scratch_root: Path | str | None = None,
    dcim_dir: Path | str | None = None,
    plan_json: Path | str | None = None,
    scratch_files: Sequence[Path | str] = (),
    expected_md5: Optional[Mapping[str, str]] = None,
    limit: Optional[int] = None,
    min_free_gb: float = 10.0,
    profile: Optional[HardwareProfile] = None,
    ingest_workers: Optional[int] = None,
    **crawler_kwargs: Any,
) -> list[ClipResult]:
    """Run one crawl batch. ``expected_md5`` maps master file name -> Drive ``md5Checksum`` (remote mode).

    ``profile`` (from ``vidx.core.hardware_profile``) sets hwaccel, the codec ladder and the scratch cap; ``ingest_workers``
    overrides the profile's worker count. Both default to the v0.9 behaviour.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    with zero_cost_env():
        assert_zero_cost()
        cfg = CrawlerConfig(project_dir=Path(project_dir), scratch_root=Path(scratch_root) if scratch_root else None,
                            min_free_gb=min_free_gb, profile=profile, ingest_workers=ingest_workers)
        hints = chapter_hints_from_plan(load_audit_plan(plan_json)) if plan_json else {}
        crawler = RollingBatchCrawler(cfg, chapter_hints=hints, **crawler_kwargs)
        if mode == "local_dcim_mode1":
            dcim = Path(dcim_dir) if dcim_dir else Path.home() / "Desktop" / "DCIM"
            clips = discover_local_dcim_mode1(dcim, plan_json, chapter_hints=hints)
            if limit:
                clips = clips[:limit]
            return crawler.run_local_dcim_mode1(clips)
        md5s = dict(expected_md5 or {})
        clips = [make_source(p, where="drive_scratch", expected_md5=md5s.get(Path(p).name), chapter_hint=hints.get(
            (parse_master_name(Path(p).name) or {}).get("clip_key", ""))) for p in scratch_files]
        return crawler.run_remote_drive_batch(clips)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Disk-safe rolling shot-window crawler (local ffmpeg only, $0).")
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--project-dir", default="projects/full_bike_trip_film")
    ap.add_argument("--plan-json", default=None, help="drive_200gb_audit_and_reprocess_plan.json (mode1 manifest + chapters)")
    ap.add_argument("--dcim-dir", default=None)
    ap.add_argument("--scratch-root", default=os.environ.get("SCRATCH"))
    ap.add_argument("--scratch-file", action="append", default=[], help="remote mode: a downloaded .insv (repeatable)")
    ap.add_argument("--md5", action="append", default=[], help="remote mode: NAME=MD5 from Drive (repeatable)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--min-free-gb", type=float, default=10.0)
    ap.add_argument("--hw-profile", action="store_true",
                    help="v1.0: detect this machine's hardware profile and use its codecs, workers and scratch cap")
    ap.add_argument("--ingest-workers", type=int, default=None, help="clips in flight (default: profile, else 1)")
    ap.add_argument("--print-hw-profile", action="store_true", help="print the detected profile JSON and exit")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    profile: Optional[HardwareProfile] = None
    if args.hw_profile or args.print_hw_profile:
        from vidx.core.hardware_profile import HardwareProfileError, build_profile

        try:
            probe, profile = build_profile(cli={"scratch_root": args.scratch_root, "ingest_workers": args.ingest_workers})
        except HardwareProfileError as exc:
            print(f"hardware profile error: {exc}", file=sys.stderr)
            return 2
        if args.print_hw_profile:
            print(json.dumps({"probe": probe.to_dict(), "profile": profile.to_dict()}, sort_keys=True, indent=2))
            return 0
    md5s = dict(kv.split("=", 1) for kv in args.md5)
    try:
        results = crawl(args.mode, args.project_dir, scratch_root=args.scratch_root, dcim_dir=args.dcim_dir,
                        plan_json=args.plan_json, scratch_files=args.scratch_file, expected_md5=md5s, limit=args.limit,
                        min_free_gb=args.min_free_gb, profile=profile, ingest_workers=args.ingest_workers)
    except DiskFloorError as exc:
        print(f"ABORT disk floor: {exc}", file=sys.stderr)
        return 3
    for r in results:
        print(json.dumps(r.as_dict()))
    return 0 if all(r.status in ("verified", "skipped_done", "skipped_unsupported") for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
