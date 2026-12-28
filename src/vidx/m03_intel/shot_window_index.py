"""Phase 1C — Shot-Window Index (JSONL + SQLite), query-driven resolver, and the 10 GB disk-floor guard ($0.00).

Implements the schema from Claude Fable's master plan (`03_intel/fable_full_film_master_plan.md`, section 1):

* One *shot window* = 2–4 s of one master clip, keyed ``window_id = "{date}_{seq}#w{idx:04d}"``.
  Clip numbers alone are not unique across days, so ``(date, seq)`` is the composite key.
* Every window carries exactly four camera-relative directions (yaw ``0/90/180/270``).  Semantic roles are assigned
  from *content* (VLM, later), never from yaw, and come from a closed vocabulary (``ROLES``).  Until the decoupled GPU
  pass runs, ``role`` is ``None`` ("pending") — except that cheap pixel signals may mark a direction ``unusable``.
* Persistence: per-clip JSONL (``03_intel/shot_windows_v2/{clip_key}.jsonl``, the authoritative record) compiled /
  upserted into ``03_intel/shot_window_index.sqlite`` (query layer, rebuildable from the JSONL at any time).
* Query API: :func:`query_windows`, :func:`find_jeep_dance_candidates`, and
  :func:`resolve_query_yaml_to_lock`, which turns declarative ``query: {...}`` beats into a reproducible
  ``.lock.yaml``.
* :class:`DiskGuard`: the SSD safety layer used by the rolling crawler — 10 GB free-space floor on
  ``/System/Volumes/Data``, admission control, a 30 s watchdog, and a purge routine that refuses to delete anything that
  does not resolve strictly under the scratch root (never ``Desktop/DCIM`` or Google Drive).

Nothing here talks to a network or a paid API.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Sequence

import yaml

PIPELINE_VERSION = "idx-1.0"
SCHEMA_VERSION = "vidx.shot_window_index/v1"
LOCK_SCHEMA = "vidx.shot_window_lock/v1"

YAWS: tuple[int, ...] = (0, 90, 180, 270)

ROLES: tuple[str, ...] = (
    "road_ahead",
    "rider_selfie",
    "companion_group",
    "jeep_dance_party",
    "wildlife",
    "landscape_vista",
    "camp_night",
    "village_people",
    "checkpost_officials",
    "interior",
    "unusable",
)

# Closed vocabularies handed to the VLM prompt (kept here so the index and the GPU worker agree).
ACTIVITIES: tuple[str, ...] = (
    "riding", "walking", "standing", "sitting", "dancing", "standing_on_vehicle", "eating", "talking",
    "cooking", "camping", "none",
)
VEHICLES: tuple[str, ...] = ("jeep", "motorbike", "car", "bus", "truck", "auto_rickshaw", "none")
ANIMALS: tuple[str, ...] = ("elephant", "gaur", "horse", "dog", "cow", "deer", "bird", "monkey", "none")

JEEP_DANCE_DATES: tuple[str, str] = ("2025-12-25", "2025-12-26")
JEEP_DANCE_ACTIVITIES: frozenset[str] = frozenset({"dancing", "standing_on_vehicle"})

# Cheap-signal usability floor: below this a direction is black / blank and cannot be cut in.
_MIN_USABLE_LAP_VAR = 5.0
_MIN_USABLE_LUMA = 6.0

_DATE_RE = re.compile(r"^(\d{4})-?(\d{2})-?(\d{2})$")
_CLIP_KEY_RE = re.compile(r"^(\d{8})_(\d{3,4})$")
_WINDOW_ID_RE = re.compile(r"^(\d{8})_(\d{3,4})#w(\d{4,})$")


class WindowSchemaError(ValueError):
    """A shot window violates the closed-vocabulary / structural schema."""


# --------------------------------------------------------------------------------------------------
# 1. Keys & helpers
# --------------------------------------------------------------------------------------------------
def normalize_date(value: Any) -> str:
    """Accept ``date``, ``datetime``, ``YYYY-MM-DD`` or ``YYYYMMDD`` and return ISO ``YYYY-MM-DD``."""
    if isinstance(value, _dt.datetime):
        return value.date().isoformat()
    if isinstance(value, _dt.date):
        return value.isoformat()
    m = _DATE_RE.match(str(value).strip())
    if not m:
        raise ValueError(f"unparseable date: {value!r}")
    iso = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    _dt.date.fromisoformat(iso)  # validates month/day ranges
    return iso


def make_clip_key(date: Any, seq: Any) -> str:
    """``("2025-12-25", 199) -> "20251225_199"``."""
    return f"{normalize_date(date).replace('-', '')}_{int(seq):03d}"


def parse_clip_key(clip_key: str) -> tuple[str, int]:
    """``"20251225_199" -> ("2025-12-25", 199)``."""
    m = _CLIP_KEY_RE.match(clip_key)
    if not m:
        raise ValueError(f"bad clip_key: {clip_key!r}")
    return normalize_date(m.group(1)), int(m.group(2))


def make_window_id(clip_key: str, idx: int) -> str:
    parse_clip_key(clip_key)
    return f"{clip_key}#w{int(idx):04d}"


def parse_window_id(window_id: str) -> tuple[str, int, int]:
    """``"20251225_199#w0042" -> ("2025-12-25", 199, 42)``."""
    m = _WINDOW_ID_RE.match(window_id)
    if not m:
        raise ValueError(f"bad window_id: {window_id!r}")
    return normalize_date(m.group(1)), int(m.group(2)), int(m.group(3))


def clarity_from_laplacian(lap_var: float) -> float:
    """Map Laplacian variance to ``[0,1)`` (``310.4 -> 0.61``, matching the plan's illustrative record)."""
    lv = max(0.0, float(lap_var))
    return round(lv / (lv + 200.0), 4)


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def combine_arousal(visual: float, audio: float, speech: float) -> float:
    """Deterministic blend used by every writer so ``combined`` is comparable across clips."""
    return round(_clip01(0.40 * visual + 0.35 * audio + 0.25 * speech), 4)


def blank_direction(yaw: int) -> dict[str, Any]:
    """A pending (pre-VLM) direction record."""
    return {
        "yaw": int(yaw),
        "role": None,
        "role_conf": 0.0,
        "tags": {
            "subjects": [], "people_count": 0, "faces": 0, "activity": None, "vehicle": None, "animal": None,
            "setting": None, "time_of_day": None,
        },
        "caption": "",
        "clarity": 0.0,
        "lap_var": 0.0,
        "exposure": {"luma": 0.0, "clip_lo": 0.0, "clip_hi": 0.0},
        "roll_deg": 0.0,
        "frame": None,
        "usable": False,
    }


def blank_window(clip_key: str, idx: int, t0: float, t1: float) -> dict[str, Any]:
    """A schema-complete window with neutral values (writers fill in what they measured)."""
    return {
        "window_id": make_window_id(clip_key, idx),
        "clip_key": clip_key,
        "t0": float(t0),
        "t1": float(t1),
        "wall_clock": None,
        "chapter_hint": None,
        "master": {"file": None, "source_kind": "insv", "where": None, "md5": None, "fps": None, "lens_px": None,
                   "has_imu": None, "hstack": "1-0"},
        "directions": [blank_direction(y) for y in YAWS],
        "best_yaw": 0,
        "motion": {"speed": 0.0, "turn": 0.0, "pacing_tier": None},
        "audio": {"speech_snr_db": None, "wind_ratio": None, "music_score": 0.0, "laughter_peaks": [],
                  "breath_cuts": []},
        "dialogue": [],
        "arousal": {"visual": 0.0, "audio": 0.0, "speech": 0.0, "combined": 0.0},
        "geo": {"place": None, "lat": None, "lon": None, "elev_m": None, "source": None, "conf": 0.0,
                "weather": None, "fact_card_id": None},
        "extract": {"status": "pending", "path": None, "yaws": []},
        "provenance": {"pipeline": PIPELINE_VERSION, "vlm": None, "asr": None},
    }


# --------------------------------------------------------------------------------------------------
# 2. Validation
# --------------------------------------------------------------------------------------------------
_REQUIRED_TOP = (
    "window_id", "clip_key", "t0", "t1", "wall_clock", "chapter_hint", "master", "directions", "best_yaw", "motion",
    "audio", "dialogue", "arousal", "geo", "extract", "provenance",
)
_REQUIRED_DIR = ("yaw", "role", "role_conf", "tags", "caption", "clarity", "lap_var", "exposure", "roll_deg",
                 "frame", "usable")


def validate_window(win: Mapping[str, Any]) -> None:
    """Raise :class:`WindowSchemaError` unless ``win`` matches the Shot-Window schema (fail-closed)."""
    missing = [k for k in _REQUIRED_TOP if k not in win]
    if missing:
        raise WindowSchemaError(f"window missing keys: {missing}")
    try:
        date, seq, idx = parse_window_id(win["window_id"])
    except ValueError as exc:
        raise WindowSchemaError(str(exc)) from exc
    if win["clip_key"] != make_clip_key(date, seq):
        raise WindowSchemaError(f"clip_key {win['clip_key']!r} does not match window_id {win['window_id']!r}")
    if not (float(win["t1"]) > float(win["t0"]) >= 0.0):
        raise WindowSchemaError(f"bad time range t0={win['t0']} t1={win['t1']}")
    dirs = win["directions"]
    if sorted(int(d.get("yaw", -1)) for d in dirs) != sorted(YAWS):
        raise WindowSchemaError(f"directions must be exactly yaws {list(YAWS)}")
    for d in dirs:
        dmiss = [k for k in _REQUIRED_DIR if k not in d]
        if dmiss:
            raise WindowSchemaError(f"direction yaw={d.get('yaw')} missing keys: {dmiss}")
        role = d["role"]
        if role is not None and role not in ROLES:
            raise WindowSchemaError(f"role {role!r} is outside the closed vocabulary {ROLES}")
        if not 0.0 <= float(d["role_conf"]) <= 1.0:
            raise WindowSchemaError("role_conf must be in [0,1]")
    if int(win["best_yaw"]) not in YAWS:
        raise WindowSchemaError(f"best_yaw {win['best_yaw']!r} not in {YAWS}")


# --------------------------------------------------------------------------------------------------
# 3. JSONL persistence (authoritative per-clip record)
# --------------------------------------------------------------------------------------------------
def clip_jsonl_path(jsonl_dir: Path | str, clip_key: str) -> Path:
    parse_clip_key(clip_key)
    return Path(jsonl_dir) / f"{clip_key}.jsonl"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def write_clip_jsonl(jsonl_dir: Path | str, clip_key: str, windows: Sequence[Mapping[str, Any]]) -> Path:
    """Atomically (re)write ``{clip_key}.jsonl`` with one validated window per line, ordered by window id."""
    for w in windows:
        validate_window(w)
        if w["clip_key"] != clip_key:
            raise WindowSchemaError(f"window {w['window_id']} does not belong to clip {clip_key}")
    ordered = sorted(windows, key=lambda w: w["window_id"])
    text = "".join(json.dumps(w, ensure_ascii=False, sort_keys=True) + "\n" for w in ordered)
    path = clip_jsonl_path(jsonl_dir, clip_key)
    _atomic_write_text(path, text)
    return path


def read_clip_jsonl(path: Path | str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


# --------------------------------------------------------------------------------------------------
# 4. SQLite schema, upsert, compile
# --------------------------------------------------------------------------------------------------
_DDL = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS windows (
    window_id TEXT PRIMARY KEY,
    clip_key TEXT NOT NULL,
    date TEXT NOT NULL,
    seq INTEGER NOT NULL,
    idx INTEGER NOT NULL,
    t0 REAL NOT NULL,
    t1 REAL NOT NULL,
    wall_clock TEXT,
    chapter_hint TEXT,
    master_file TEXT,
    master_md5 TEXT,
    source_kind TEXT,
    best_yaw INTEGER,
    speed REAL,
    pacing_tier TEXT,
    music_score REAL,
    speech_snr_db REAL,
    wind_ratio REAL,
    arousal_visual REAL,
    arousal_audio REAL,
    arousal_speech REAL,
    combined_arousal REAL,
    place TEXT,
    geo_source TEXT,
    extract_status TEXT,
    extract_path TEXT,
    pipeline TEXT,
    people_max INTEGER NOT NULL DEFAULT 0,
    usable_any INTEGER NOT NULL DEFAULT 0,
    json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS directions (
    window_id TEXT NOT NULL,
    yaw INTEGER NOT NULL,
    clip_key TEXT NOT NULL,
    date TEXT NOT NULL,
    role TEXT,
    role_conf REAL,
    usable INTEGER NOT NULL,
    combined_arousal REAL,
    music_score REAL,
    people_count INTEGER,
    faces INTEGER,
    activity TEXT,
    vehicle TEXT,
    animal TEXT,
    setting TEXT,
    time_of_day TEXT,
    clarity REAL,
    roll_deg REAL,
    frame TEXT,
    caption TEXT,
    PRIMARY KEY (window_id, yaw),
    FOREIGN KEY (window_id) REFERENCES windows(window_id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS gpu_queue (
    queue_id INTEGER PRIMARY KEY AUTOINCREMENT,
    clip_key TEXT NOT NULL,
    kind TEXT NOT NULL,
    window_id TEXT,
    yaw INTEGER,
    path TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    priority INTEGER NOT NULL DEFAULT 0,
    UNIQUE (kind, path)
);
CREATE INDEX IF NOT EXISTS ix_windows_clip ON windows (clip_key, idx);
CREATE INDEX IF NOT EXISTS ix_windows_date_arousal ON windows (date, combined_arousal);
CREATE INDEX IF NOT EXISTS ix_dir_composite ON directions (clip_key, role, date, usable, combined_arousal);
CREATE INDEX IF NOT EXISTS ix_dir_role_date ON directions (role, date, usable, combined_arousal);
CREATE INDEX IF NOT EXISTS ix_gpu_pending ON gpu_queue (status, kind, priority);
"""


@contextmanager
def connect(db_path: Path | str, *, readonly: bool = False) -> Iterator[sqlite3.Connection]:
    """Open the index DB (creating the schema unless ``readonly``) and always close it."""
    db_path = Path(db_path)
    if readonly:
        if not db_path.exists():
            raise FileNotFoundError(f"index db not found: {db_path}")
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    else:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(str(db_path), timeout=30.0)
        con.execute("PRAGMA journal_mode=WAL")
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    try:
        if not readonly:
            con.executescript(_DDL)
            con.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('schema', ?)", (SCHEMA_VERSION,))
            con.commit()
        yield con
    finally:
        con.close()


def init_db(db_path: Path | str) -> Path:
    with connect(db_path):
        pass
    return Path(db_path)


def _g(d: Mapping[str, Any], *path: str, default: Any = None) -> Any:
    cur: Any = d
    for p in path:
        if not isinstance(cur, Mapping) or p not in cur:
            return default
        cur = cur[p]
    return default if cur is None else cur


def _insert_window(con: sqlite3.Connection, w: Mapping[str, Any]) -> None:
    date, seq, idx = parse_window_id(w["window_id"])
    dirs = w["directions"]
    people_max = max((int(_g(d, "tags", "people_count", default=0) or 0) for d in dirs), default=0)
    usable_any = int(any(bool(d["usable"]) for d in dirs))
    comb = float(_g(w, "arousal", "combined", default=0.0))
    music = float(_g(w, "audio", "music_score", default=0.0))
    con.execute("DELETE FROM windows WHERE window_id = ?", (w["window_id"],))  # cascades to directions
    con.execute(
        "INSERT INTO windows (window_id, clip_key, date, seq, idx, t0, t1, wall_clock, chapter_hint, master_file, "
        "master_md5, source_kind, best_yaw, speed, pacing_tier, music_score, speech_snr_db, wind_ratio, "
        "arousal_visual, arousal_audio, arousal_speech, combined_arousal, place, geo_source, extract_status, "
        "extract_path, pipeline, people_max, usable_any, json) VALUES "
        "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            w["window_id"], w["clip_key"], date, seq, idx, float(w["t0"]), float(w["t1"]), w["wall_clock"],
            w["chapter_hint"], _g(w, "master", "file"), _g(w, "master", "md5"), _g(w, "master", "source_kind"),
            int(w["best_yaw"]), float(_g(w, "motion", "speed", default=0.0)), _g(w, "motion", "pacing_tier"),
            music, _g(w, "audio", "speech_snr_db"), _g(w, "audio", "wind_ratio"),
            float(_g(w, "arousal", "visual", default=0.0)), float(_g(w, "arousal", "audio", default=0.0)),
            float(_g(w, "arousal", "speech", default=0.0)), comb, _g(w, "geo", "place"), _g(w, "geo", "source"),
            _g(w, "extract", "status"), _g(w, "extract", "path"), _g(w, "provenance", "pipeline"), people_max,
            usable_any, json.dumps(w, ensure_ascii=False, sort_keys=True),
        ),
    )
    for d in dirs:
        tags = d.get("tags") or {}
        con.execute(
            "INSERT INTO directions (window_id, yaw, clip_key, date, role, role_conf, usable, combined_arousal, "
            "music_score, people_count, faces, activity, vehicle, animal, setting, time_of_day, clarity, roll_deg, "
            "frame, caption) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                w["window_id"], int(d["yaw"]), w["clip_key"], date, d["role"], float(d["role_conf"]),
                int(bool(d["usable"])), comb, music, int(tags.get("people_count") or 0), int(tags.get("faces") or 0),
                tags.get("activity"), tags.get("vehicle"), tags.get("animal"), tags.get("setting"),
                tags.get("time_of_day"), float(d["clarity"]), float(d["roll_deg"]), d["frame"], d.get("caption", ""),
            ),
        )


def upsert_windows(
    db_path: Path | str,
    windows: Iterable[Mapping[str, Any]],
    *,
    replace_clips: bool = False,
) -> int:
    """Validate and upsert windows. With ``replace_clips`` every clip present in ``windows`` is first cleared, so a
    re-run that yields fewer windows leaves no stale rows. Returns the number of windows written."""
    wins = list(windows)
    for w in wins:
        validate_window(w)
    with connect(db_path) as con:
        with con:  # one transaction
            if replace_clips:
                for ck in sorted({w["clip_key"] for w in wins}):
                    con.execute("DELETE FROM windows WHERE clip_key = ?", (ck,))
            for w in wins:
                _insert_window(con, w)
    return len(wins)


def compile_jsonl_to_sqlite(jsonl_dir: Path | str, db_path: Path | str) -> dict[str, int]:
    """(Re)compile every ``*.jsonl`` in ``jsonl_dir`` into the DB (clip-level replace). Safe to run repeatedly."""
    clips = windows_n = 0
    for p in sorted(Path(jsonl_dir).glob("*.jsonl")):
        wins = read_clip_jsonl(p)
        if not wins:
            continue
        windows_n += upsert_windows(db_path, wins, replace_clips=True)
        clips += 1
    return {"clips": clips, "windows": windows_n}


def get_window(db_path: Path | str, window_id: str) -> Optional[dict[str, Any]]:
    with connect(db_path, readonly=True) as con:
        row = con.execute("SELECT json FROM windows WHERE window_id = ?", (window_id,)).fetchone()
    return json.loads(row["json"]) if row else None


def clip_windows(db_path: Path | str, clip_key: str) -> list[dict[str, Any]]:
    with connect(db_path, readonly=True) as con:
        rows = con.execute("SELECT json FROM windows WHERE clip_key = ? ORDER BY idx", (clip_key,)).fetchall()
    return [json.loads(r["json"]) for r in rows]


def export_clip_jsonl(db_path: Path | str, clip_key: str, jsonl_dir: Path | str) -> Path:
    """Rewrite the clip's JSONL from the DB (used after GPU results are merged)."""
    return write_clip_jsonl(jsonl_dir, clip_key, clip_windows(db_path, clip_key))


def apply_vlm_result(
    db_path: Path | str,
    window_id: str,
    yaw: int,
    *,
    role: Optional[str],
    role_conf: float,
    tags: Optional[Mapping[str, Any]] = None,
    caption: str = "",
    vlm: str = "Qwen3-VL-4B-Instruct-4bit",
) -> dict[str, Any]:
    """Merge one closed-vocabulary VLM answer into a direction (fail-closed on unknown roles)."""
    if role is not None and role not in ROLES:
        raise WindowSchemaError(f"role {role!r} is outside the closed vocabulary")
    win = get_window(db_path, window_id)
    if win is None:
        raise KeyError(window_id)
    for d in win["directions"]:
        if int(d["yaw"]) == int(yaw):
            d["role"] = role
            d["role_conf"] = round(_clip01(role_conf), 4)
            if tags:
                d["tags"] = {**d["tags"], **dict(tags)}
            d["caption"] = caption
            if role == "unusable":
                d["usable"] = False
            break
    else:
        raise KeyError(f"yaw {yaw} not in {window_id}")
    win["provenance"]["vlm"] = vlm
    upsert_windows(db_path, [win])
    return win


# --------------------------------------------------------------------------------------------------
# 5. GPU hand-off queue (frames -> Qwen3-VL, FLAC -> whisper)
# --------------------------------------------------------------------------------------------------
def enqueue_gpu_task(
    db_path: Path | str,
    *,
    clip_key: str,
    kind: str,
    path: str,
    window_id: Optional[str] = None,
    yaw: Optional[int] = None,
    priority: int = 0,
) -> bool:
    """Queue one frame (``kind='vlm_frame'``) or FLAC (``kind='whisper_flac'``). Idempotent; returns True if new."""
    if kind not in ("vlm_frame", "whisper_flac"):
        raise ValueError(f"unknown gpu task kind {kind!r}")
    with connect(db_path) as con:
        with con:
            cur = con.execute(
                "INSERT OR IGNORE INTO gpu_queue (clip_key, kind, window_id, yaw, path, priority) VALUES (?,?,?,?,?,?)",
                (clip_key, kind, window_id, yaw, str(path), int(priority)),
            )
            return cur.rowcount > 0


def pending_gpu_tasks(db_path: Path | str, *, kind: Optional[str] = None, limit: int = 100) -> list[dict[str, Any]]:
    sql = "SELECT * FROM gpu_queue WHERE status = 'pending'"
    args: list[Any] = []
    if kind:
        sql += " AND kind = ?"
        args.append(kind)
    sql += " ORDER BY priority DESC, queue_id LIMIT ?"
    args.append(int(limit))
    with connect(db_path, readonly=True) as con:
        return [dict(r) for r in con.execute(sql, args).fetchall()]


def mark_gpu_task(db_path: Path | str, queue_id: int, status: str) -> None:
    if status not in ("pending", "running", "done", "failed"):
        raise ValueError(status)
    with connect(db_path) as con:
        with con:
            con.execute("UPDATE gpu_queue SET status = ? WHERE queue_id = ?", (status, int(queue_id)))


# --------------------------------------------------------------------------------------------------
# 6. Query API
# --------------------------------------------------------------------------------------------------
# `prefer` -> ORDER BY (whitelisted; never interpolated from user input).
_PREFER_ORDER: dict[str, str] = {
    "arousal": "combined_arousal DESC, clarity DESC",
    "clarity": "clarity DESC, combined_arousal DESC",
    "music": "music_score DESC, combined_arousal DESC",
    "people": "people_count DESC, combined_arousal DESC",
    "role_conf": "role_conf DESC, combined_arousal DESC",
    "chronological": "date ASC, clip_key ASC, idx ASC",
}


def _query_sql(
    *,
    role: Optional[str],
    date_from: Optional[str],
    date_to: Optional[str],
    people_min: Optional[int],
    min_clarity: float,
    activity: Optional[str],
    vehicle: Optional[str],
    animal: Optional[str],
    usable_only: bool,
    extra_where: str = "",
    extra_args: Sequence[Any] = (),
) -> tuple[str, list[Any]]:
    where: list[str] = []
    args: list[Any] = []
    if usable_only:
        where.append("d.usable = 1")
    if role is not None:
        if role not in ROLES:
            raise ValueError(f"unknown role {role!r}; closed vocabulary is {ROLES}")
        where.append("d.role = ?")
        args.append(role)
    if date_from is not None:
        where.append("d.date >= ?")
        args.append(normalize_date(date_from))
    if date_to is not None:
        where.append("d.date <= ?")
        args.append(normalize_date(date_to))
    if people_min is not None:
        where.append("d.people_count >= ?")
        args.append(int(people_min))
    if min_clarity and float(min_clarity) > 0:
        where.append("d.clarity >= ?")
        args.append(float(min_clarity))
    for col, val in (("activity", activity), ("vehicle", vehicle), ("animal", animal)):
        if val is not None:
            where.append(f"d.{col} = ?")
            args.append(val)
    if extra_where:
        where.append(extra_where)
        args.extend(extra_args)
    return (" WHERE " + " AND ".join(where)) if where else "", args


_SELECT_COLS = (
    "d.window_id AS window_id, d.clip_key AS clip_key, d.date AS date, w.idx AS idx, w.t0 AS t0, w.t1 AS t1, "
    "d.yaw AS yaw, d.role AS role, d.role_conf AS role_conf, d.people_count AS people_count, d.faces AS faces, "
    "d.activity AS activity, d.vehicle AS vehicle, d.animal AS animal, d.setting AS setting, d.clarity AS clarity, "
    "d.combined_arousal AS combined_arousal, d.music_score AS music_score, d.frame AS frame, "
    "w.wall_clock AS wall_clock, w.chapter_hint AS chapter_hint, w.master_file AS master_file, "
    "w.extract_status AS extract_status, w.extract_path AS extract_path"
)


def _run_ranked(
    db_path: Path | str,
    where_sql: str,
    args: list[Any],
    order_by: str,
    limit: int,
    one_per_window: bool,
    score_sql: str = "0.0",
) -> list[dict[str, Any]]:
    # Layered so every ORDER BY term is an unambiguous alias: base -> rank directions within a window -> global top-N.
    base = (
        f"SELECT {_SELECT_COLS}, ({score_sql}) AS score "
        f"FROM directions d JOIN windows w ON w.window_id = d.window_id{where_sql}"
    )
    ranked = f"SELECT *, ROW_NUMBER() OVER (PARTITION BY window_id ORDER BY {order_by}) AS rn FROM ({base})"
    outer = f"SELECT * FROM ({ranked})" + (" WHERE rn = 1" if one_per_window else "")
    outer += f" ORDER BY {order_by}, window_id, yaw LIMIT ?"
    with connect(db_path, readonly=True) as con:
        rows = con.execute(outer, [*args, int(limit)]).fetchall()
    out = []
    for r in rows:
        rec = dict(r)
        rec.pop("rn", None)
        out.append(rec)
    return out


def query_windows(
    db_path: Path | str,
    *,
    role: Optional[str] = None,
    date_from: Any = None,
    date_to: Any = None,
    people_min: Optional[int] = None,
    min_clarity: float = 0.0,
    activity: Optional[str] = None,
    vehicle: Optional[str] = None,
    animal: Optional[str] = None,
    prefer: str = "arousal",
    limit: int = 10,
    usable_only: bool = True,
    one_per_window: bool = True,
) -> list[dict[str, Any]]:
    """Top-``limit`` (window, direction) hits ranked by ``prefer`` (``arousal|clarity|music|people|role_conf|chronological``).

    ``date_from``/``date_to`` are inclusive shooting dates. By default only usable directions are considered and each
    window contributes only its best-ranked matching direction. Ties break on ``window_id`` then ``yaw`` so results are
    deterministic (required for reproducible ``.lock.yaml`` files).
    """
    if prefer not in _PREFER_ORDER:
        raise ValueError(f"unknown prefer {prefer!r}; choose from {sorted(_PREFER_ORDER)}")
    where_sql, args = _query_sql(
        role=role, date_from=date_from, date_to=date_to, people_min=people_min, min_clarity=min_clarity,
        activity=activity, vehicle=vehicle, animal=animal, usable_only=usable_only,
    )
    return _run_ranked(db_path, where_sql, args, _PREFER_ORDER[prefer], limit, one_per_window)


def find_jeep_dance_candidates(db_path: Path | str, *, limit: int = 20, min_clarity: float = 0.0) -> list[dict[str, Any]]:
    """Fable's Jeep-Dance conjunction.

    Hard filters: shooting date in ``[2025-12-25, 2025-12-26]``, ``people >= 3``, and (``vehicle == 'jeep'`` or
    ``role == 'jeep_dance_party'``), usable direction. A bare ``jeep`` query would also return the Kinnakorai villagers
    beside parked Jeeps on Dec 23 — the date + crowd conjunction is what excludes it.

    Ranking: ``combined_arousal + 0.75 * music_score`` plus ``+0.25`` when the activity is dancing / standing on the
    vehicle (soft, because the VLM may not have tagged activity yet).  Each hit carries ``strict_activity``.
    """
    date_from, date_to = JEEP_DANCE_DATES
    extra = "(d.vehicle = 'jeep' OR d.role = 'jeep_dance_party')"
    where_sql, args = _query_sql(
        role=None, date_from=date_from, date_to=date_to, people_min=3, min_clarity=min_clarity, activity=None,
        vehicle=None, animal=None, usable_only=True, extra_where=extra,
    )
    score = (
        "d.combined_arousal + 0.75 * COALESCE(d.music_score, 0.0) + "
        "CASE WHEN d.activity IN ('dancing', 'standing_on_vehicle') THEN 0.25 ELSE 0.0 END"
    )
    rows = _run_ranked(db_path, where_sql, args, "score DESC, clarity DESC", limit, True, score_sql=score)
    for r in rows:
        r["strict_activity"] = r.get("activity") in JEEP_DANCE_ACTIVITIES
        r["score"] = round(float(r["score"]), 4)
    return rows


# --------------------------------------------------------------------------------------------------
# 7. Declarative query YAML -> reproducible `.lock.yaml`
# --------------------------------------------------------------------------------------------------
_QUERY_KEYS = frozenset({
    "role", "date", "date_from", "date_to", "people_min", "min_clarity", "activity", "vehicle", "animal", "prefer",
    "limit", "pick", "jeep_dance",
})


class UnresolvedQueryError(RuntimeError):
    """Raised by ``resolve_query_yaml_to_lock(strict=True)`` when a beat matched nothing."""


def _find_query_beats(node: Any, path: str = "$") -> Iterator[tuple[str, str, dict[str, Any]]]:
    """Yield ``(beat_id, path, query)`` for every mapping carrying a ``query:`` mapping (document order)."""
    if isinstance(node, Mapping):
        q = node.get("query")
        if isinstance(q, Mapping):
            bid = str(node.get("id") or node.get("beat_id") or node.get("name") or path)
            yield bid, path, dict(q)
        for k, v in node.items():
            if k == "query":
                continue
            yield from _find_query_beats(v, f"{path}.{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _find_query_beats(v, f"{path}[{i}]")


def _db_fingerprint(db_path: Path | str) -> dict[str, Any]:
    h = hashlib.sha256()
    n = 0
    with connect(db_path, readonly=True) as con:
        for row in con.execute("SELECT window_id, json FROM windows ORDER BY window_id"):
            h.update(row["window_id"].encode())
            h.update(row["json"].encode())
            n += 1
    return {"windows": n, "sha256": h.hexdigest()}


def _run_beat_query(db_path: Path | str, q: Mapping[str, Any]) -> list[dict[str, Any]]:
    unknown = set(q) - _QUERY_KEYS
    if unknown:
        raise ValueError(f"unknown query keys {sorted(unknown)}; allowed: {sorted(_QUERY_KEYS)}")
    pick = int(q.get("pick", q.get("limit", 1)))
    date = q.get("date")
    date_from = q.get("date_from", date)
    date_to = q.get("date_to", date)
    if q.get("jeep_dance"):
        hits = find_jeep_dance_candidates(db_path, limit=max(pick, 1), min_clarity=float(q.get("min_clarity", 0.0)))
        return hits[:pick]
    return query_windows(
        db_path, role=q.get("role"), date_from=date_from, date_to=date_to, people_min=q.get("people_min"),
        min_clarity=float(q.get("min_clarity", 0.0)), activity=q.get("activity"), vehicle=q.get("vehicle"),
        animal=q.get("animal"), prefer=q.get("prefer", "arousal"), limit=pick,
    )


def resolve_query_yaml_to_lock(
    query_yaml_path: Path | str,
    db_path: Path | str,
    out_lock_yaml_path: Path | str,
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """Resolve every ``query: {...}`` beat in a story spec to concrete window/yaw picks and write ``.lock.yaml``.

    Supported query keys: ``role, date|date_from|date_to, people_min, min_clarity, activity, vehicle, animal, prefer,
    limit|pick`` and ``jeep_dance: true`` (uses :func:`find_jeep_dance_candidates`). Unknown keys raise (fail-closed).

    The lock is deterministic: no timestamps, stable ordering, and it records the SHA-256 of the spec and a content
    fingerprint of the index, so re-resolving an unchanged spec against an unchanged DB yields a byte-identical file.
    Returns the lock document. With ``strict=True`` raises :class:`UnresolvedQueryError` (after writing) if any beat
    matched nothing.
    """
    spec_path = Path(query_yaml_path)
    raw = spec_path.read_bytes()
    spec = yaml.safe_load(raw) or {}
    beats = list(_find_query_beats(spec))
    resolved: list[dict[str, Any]] = []
    frames: list[str] = []
    seen_ids: set[str] = set()
    for bid, bpath, q in beats:
        if bid in seen_ids:
            bid = f"{bid}@{bpath}"
        seen_ids.add(bid)
        hits = _run_beat_query(db_path, q)
        picks = [
            {
                "window_id": h["window_id"], "clip_key": h["clip_key"], "date": h["date"],
                "t0": h["t0"], "t1": h["t1"], "yaw": h["yaw"], "role": h["role"],
                "score": round(float(h.get("score") or h["combined_arousal"] or 0.0), 4),
                "master_file": h["master_file"], "extract_path": h["extract_path"], "frame": h["frame"],
            }
            for h in hits
        ]
        frames.extend(p["frame"] for p in picks if p["frame"])
        resolved.append({
            "beat_id": bid, "spec_path": bpath, "query": q,
            "status": "resolved" if picks else "unresolved", "picks": picks,
        })
    lock = {
        "schema": LOCK_SCHEMA,
        "pipeline": PIPELINE_VERSION,
        "spec": {"file": spec_path.name, "sha256": hashlib.sha256(raw).hexdigest()},
        "index": _db_fingerprint(db_path),
        "resolved": resolved,
        "unresolved": [r["beat_id"] for r in resolved if r["status"] == "unresolved"],
        "contact_sheet_frames": frames,
    }
    _atomic_write_text(Path(out_lock_yaml_path), yaml.safe_dump(lock, sort_keys=False, allow_unicode=True))
    if strict and lock["unresolved"]:
        raise UnresolvedQueryError(f"unresolved beats: {lock['unresolved']}")
    return lock


# --------------------------------------------------------------------------------------------------
# 8. Disk guard
# --------------------------------------------------------------------------------------------------
GB = 1024 ** 3
DATA_VOLUME = "/System/Volumes/Data"


class DiskFloorError(RuntimeError):
    """Free space is (or would become) lower than the hard floor."""


class PurgeRefusedError(PermissionError):
    """``safe_purge`` declined to delete a path."""


@dataclass
class AdmissionDecision:
    ok: bool
    reason: str
    free_gb: float
    file_gb: float
    est_out_gb: float
    projected_free_gb: float


@dataclass
class PurgeResult:
    path: str
    purged: bool
    bytes_freed: int = 0
    reason: str = ""


def md5_file(path: Path | str, *, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.md5()  # noqa: S324 - integrity check against Drive's md5Checksum, not security
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def ffprobe_ok(path: Path | str, *, require_video: bool = True) -> bool:
    """True if ffprobe can read the file, reports a positive duration, and (optionally) a video stream."""
    try:
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if res.returncode != 0 or not res.stdout.strip():
        return False
    try:
        info = json.loads(res.stdout)
        dur = float((info.get("format") or {}).get("duration") or 0.0)
    except (ValueError, TypeError):
        return False
    if dur <= 0.0:
        return False
    if require_video and not any(s.get("codec_type") == "video" for s in info.get("streams", [])):
        return False
    return True


_VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".m4v", ".insv"}


def _default_probe(path: Path) -> bool:
    """ffprobe check that demands a video stream only for video containers (FLAC/audio outputs are fine)."""
    return ffprobe_ok(path, require_video=Path(path).suffix.lower() in _VIDEO_SUFFIXES)


def default_protected_roots() -> list[Path]:
    home = Path.home()
    return [
        home / "Desktop" / "DCIM",
        home / "Library" / "CloudStorage",
        home / "Google Drive",
        home / "My Drive",
    ]


def _nearest_existing(path: Path) -> Path:
    """Closest existing ancestor (``shutil.disk_usage`` needs a path that exists; the scratch dir is created lazily)."""
    p = Path(path).expanduser()
    while not p.exists() and p != p.parent:
        p = p.parent
    return p


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


class DiskGuard:
    """SSD safety layer: free-space floor, admission control, watchdog, and a scratch-only purge.

    ``usage_fn`` / ``probe_fn`` are injectable for tests. ``usage_fn(path) -> (total, used, free)`` bytes.

    Which volume is measured (v1.0): ``volume_path`` if given, else the volume that holds ``scratch_root`` (so an external
    scratch SSD is what gets checked), else the legacy ``/System/Volumes/Data`` (falling back to ``/``).
    """

    def __init__(
        self,
        min_free_gb: float = 10.0,
        scratch_root: Path | str | None = None,
        *,
        max_scratch_gb: float = 5.0,
        oversize_min_free_gb: float = 20.0,
        usage_fn: Optional[Callable[[str], Any]] = None,
        probe_fn: Optional[Callable[[Path], bool]] = None,
        protected_roots: Optional[Sequence[Path | str]] = None,
        volume_path: Path | str | None = None,
    ) -> None:
        self.min_free_gb = float(min_free_gb)
        self.max_scratch_gb = float(max_scratch_gb)
        self.oversize_min_free_gb = float(oversize_min_free_gb)
        self._usage_fn = usage_fn
        self.volume_path: Optional[Path] = Path(volume_path).expanduser() if volume_path is not None else None
        self._probe_fn = probe_fn or _default_probe
        roots = default_protected_roots() if protected_roots is None else [Path(p) for p in protected_roots]
        self.protected_roots = [self._resolve(p) for p in roots]
        self.scratch_root: Optional[Path] = None
        if scratch_root is not None:
            self.scratch_root = self._validate_scratch_root(Path(scratch_root))
        self._md5_cache: dict[tuple[str, int, int], str] = {}
        self.breached = threading.Event()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # -- helpers ------------------------------------------------------------------------------------
    @staticmethod
    def _resolve(p: Path) -> Path:
        try:
            return p.expanduser().resolve()
        except OSError:
            return p.expanduser().absolute()

    def _validate_scratch_root(self, root: Path) -> Path:
        resolved = self._resolve(root)
        if resolved == Path(resolved.anchor) or resolved == self._resolve(Path.home()) or len(resolved.parts) < 3:
            raise ValueError(f"refusing unsafe scratch_root: {resolved}")
        for prot in self.protected_roots:
            if _is_under(resolved, prot) or _is_under(prot, resolved):
                raise ValueError(f"scratch_root {resolved} overlaps protected path {prot}")
        return resolved

    def usage_target(self) -> str:
        """The path whose volume is measured: explicit ``volume_path``, else the scratch volume, else the data volume."""
        if self.volume_path is not None:
            return str(self.volume_path)
        if self.scratch_root is not None:
            return str(_nearest_existing(self.scratch_root))
        return DATA_VOLUME

    def _usage(self) -> Any:
        fn = self._usage_fn or shutil.disk_usage
        try:
            return fn(self.usage_target())
        except (FileNotFoundError, OSError):
            return fn("/")

    def free_gb(self) -> float:
        return self._usage().free / GB

    # -- floor & admission --------------------------------------------------------------------------
    def check_floor(self) -> float:
        """Raise :class:`DiskFloorError` if free space is below the floor. Call before every ffmpeg launch."""
        free = self.free_gb()
        if free < self.min_free_gb:
            self.breached.set()
            raise DiskFloorError(f"free {free:.2f} GB < hard floor {self.min_free_gb:.2f} GB")
        return free

    def scratch_used_gb(self) -> float:
        if self.scratch_root is None or not self.scratch_root.exists():
            return 0.0
        total = 0
        for p in self.scratch_root.rglob("*"):
            try:
                if p.is_file() and not p.is_symlink():
                    total += p.stat().st_size
            except OSError:
                continue
        return total / GB

    def can_admit(self, file_gb: float, est_out_gb: float = 0.0, *, counts_toward_scratch: bool = True) -> AdmissionDecision:
        """Admission rule: ``free - file - est_out >= min_free`` plus the 5 GB rolling scratch cap.

        ``file_gb`` is the new bytes that will land on the SSD (pass ``0`` for in-place DCIM reads). A single file larger
        than the scratch cap (the 7.09 GB master) is admitted only when scratch is empty and free >= 20 GB.
        """
        free = self.free_gb()
        projected = free - float(file_gb) - float(est_out_gb)
        mk = lambda ok, why: AdmissionDecision(ok, why, round(free, 3), float(file_gb), float(est_out_gb), round(projected, 3))  # noqa: E731
        if projected < self.min_free_gb:
            return mk(False, f"projected free {projected:.2f} GB < floor {self.min_free_gb:.2f} GB")
        if counts_toward_scratch and file_gb > 0:
            used = self.scratch_used_gb()
            if used + file_gb > self.max_scratch_gb:
                oversize = file_gb > self.max_scratch_gb
                if oversize and used == 0.0 and free >= self.oversize_min_free_gb:
                    return mk(True, "oversize master admitted alone")
                if oversize and used == 0.0:
                    return mk(False, f"oversize master needs >= {self.oversize_min_free_gb:.0f} GB free (have {free:.2f})")
                return mk(False, f"scratch cap: {used:.2f} + {file_gb:.2f} GB > {self.max_scratch_gb:.2f} GB")
        return mk(True, "ok")

    def admit(self, file_gb: float, est_out_gb: float = 0.0, **kw: Any) -> AdmissionDecision:
        d = self.can_admit(file_gb, est_out_gb, **kw)
        if not d.ok:
            raise DiskFloorError(d.reason)
        return d

    # -- watchdog -----------------------------------------------------------------------------------
    def start_watchdog(self, interval_s: float = 30.0, on_breach: Optional[Callable[[float], None]] = None) -> None:
        """Poll free space every ``interval_s``; on breach set :attr:`breached` and call ``on_breach(free_gb)``."""
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()

        def _loop() -> None:
            while not self._stop.wait(interval_s):
                free = self.free_gb()
                if free < self.min_free_gb:
                    self.breached.set()
                    if on_breach:
                        try:
                            on_breach(free)
                        finally:
                            pass
                    return

        self._thread = threading.Thread(target=_loop, name="vidx-diskguard", daemon=True)
        self._thread.start()

    def stop_watchdog(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5.0)
            self._thread = None

    # -- verification & purge -----------------------------------------------------------------------
    def verify_md5(self, path: Path | str, expected: str) -> bool:
        p = Path(path)
        st = p.stat()
        key = (str(p), st.st_size, st.st_mtime_ns)
        got = self._md5_cache.get(key)
        if got is None:
            got = md5_file(p)
            self._md5_cache[key] = got
        return got.lower() == str(expected).lower()

    def _scratch_check(self, path: Path) -> Path:
        if self.scratch_root is None:
            raise PurgeRefusedError("no scratch_root configured: nothing may be purged")
        if path.is_symlink():
            raise PurgeRefusedError(f"refusing to purge a symlink: {path}")
        resolved = self._resolve(path)
        for prot in self.protected_roots:
            if _is_under(resolved, prot):
                raise PurgeRefusedError(f"{resolved} is under protected root {prot}")
        if resolved == self.scratch_root or not _is_under(resolved, self.scratch_root):
            raise PurgeRefusedError(f"{resolved} is not strictly under scratch_root {self.scratch_root}")
        if not resolved.is_file():
            raise PurgeRefusedError(f"{resolved} is not a regular file")
        return resolved

    def safe_purge(
        self,
        path: Path | str,
        *,
        expected_md5: str,
        verified_outputs: Sequence[Path | str] = (),
        require_outputs: bool = True,
    ) -> PurgeResult:
        """Delete one scratch file after proving it is safe to do so.

        Order: (1) path must resolve strictly under ``scratch_root`` (symlinks, protected roots and directories are
        refused before any I/O on the file); (2) the file's md5 must equal ``expected_md5``; (3) every output must pass
        ffprobe (and at least one must exist unless ``require_outputs=False``). Any failure raises
        :class:`PurgeRefusedError` and the file is untouched.
        """
        resolved = self._scratch_check(Path(path))
        if not self.verify_md5(resolved, expected_md5):
            raise PurgeRefusedError(f"md5 mismatch for {resolved}; not purging")
        outs = [Path(o) for o in verified_outputs]
        if require_outputs and not outs:
            raise PurgeRefusedError("no verified outputs supplied; not purging the only copy of the work")
        for o in outs:
            if not o.exists() or not self._probe_fn(o):
                raise PurgeRefusedError(f"output failed ffprobe verification: {o}")
        size = resolved.stat().st_size
        resolved.unlink()
        return PurgeResult(str(resolved), True, size, "purged")
