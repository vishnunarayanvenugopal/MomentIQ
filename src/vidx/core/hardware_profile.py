"""v1.0 hardware auto-detection: probe the machine, pick a tier, resolve the ingest/render knobs.

Standard library + ``pyyaml`` only. Every probe goes through an injectable ``run(cmd, timeout_s) -> (rc, stdout, stderr)``
callable with a 5 s timeout. Probes never raise: failures are recorded in ``HardwareProbe.probe_errors`` and the probe
falls back to the conservative ``eco`` tier. The only hard failure is an FFmpeg build that lacks the filters the pipeline
needs (``HardwareProfileError``), because no tier can run without them.

Override precedence (lowest to highest, recorded per knob in ``HardwareProfile.source``):
built-in defaults < ``configs/hardware_profiles.yaml`` tier < YAML ``machines`` pin < YAML ``overrides``
< env ``VIDX_HW_<KNOB>`` (and ``VIDX_HW_TIER`` / ``MOMENTIQ_PROFILE``) < CLI flags. Runtime clamps
(:func:`clamp_to_runtime`) run after resolution and are skipped with ``safety.clamp: false`` or ``VIDX_HW_NO_CLAMP=1``.

CLI: ``python -m vidx.core.hardware_profile`` prints the detected probe and resolved profile as JSON.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import fnmatch
import glob
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import yaml

TIERS: tuple[str, ...] = ("eco", "balanced", "pro_m4", "workstation_max")
SCHEMA = "vidx.hardware_profiles/v1"
PROBE_TIMEOUT_S = 5.0
CACHE_TTL_S = 7 * 24 * 3600.0
REQUIRED_FILTERS: tuple[str, ...] = ("v360", "hstack", "split", "sendcmd", "trim")
SMOKE_SRC = "testsrc2=s=1920x1080:r=30"
VAAPI_DEVICE = "/dev/dri/renderD128"
HEVC_HW_ENCODERS: tuple[str, ...] = ("hevc_videotoolbox", "hevc_nvenc", "hevc_vaapi", "hevc_qsv", "hevc_amf")
SOFTWARE_ENCODERS: frozenset[str] = frozenset({"libx264", "libx265"})
DEFAULT_YAML = Path(__file__).resolve().parents[3] / "configs" / "hardware_profiles.yaml"
DEFAULT_CACHE = Path.home() / ".cache" / "vidx" / "hardware_probe.json"
_PLATFORM_KEY = {"Darwin": "darwin", "Linux": "linux", "Windows": "windows"}

Runner = Callable[[Sequence[str], float], tuple[int, str, str]]


class HardwareProfileError(ValueError):
    """Invalid YAML/env/CLI value, or an FFmpeg build missing a required filter."""


# --------------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class HardwareProbe:
    os: str
    arch: str
    cpu_brand: str
    apple_chip: Optional[str]
    apple_variant: Optional[str]
    logical_cores: int
    physical_cores: int
    perf_cores: int
    ram_gb: float
    gpu_vendor: str
    gpu_name: str
    gpu_vram_gb: float
    encode_engines: int
    decode_engines: int
    hwaccels: tuple[str, ...]
    encoders_ok: tuple[str, ...]
    filters_ok: bool
    ffmpeg_version: str
    on_battery: Optional[bool]
    free_gb: Mapping[str, float]
    probe_errors: tuple[str, ...] = ()
    filters_missing: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return _plain(dataclasses.asdict(self))


@dataclass(frozen=True)
class HardwareProfile:
    tier: str
    hwaccel: Optional[str]
    extract_vcodec: str
    extract_vcodec_fallbacks: tuple[str, ...]
    render_vcodecs: tuple[str, ...]
    gpu_backend: str                      # "mlx" | "none"
    ingest_workers: int
    ffmpeg_threads: int
    score_threads: int
    prefetch_depth: int
    max_prefetch_gb: float
    min_free_disk_gb: float
    download_parallel_files: int
    download_streams: int
    fanout_max_outputs: int
    bridge_gap_windows: int
    index_decode: str
    vlm_batch_size: int
    gpu_overlap: bool
    render_chunks: int
    ingest_mode: str                      # "proxy_first" | "full_masters" (advisory until WP6 lands)
    scratch_root: Optional[str]
    encoder_args: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    safety: Mapping[str, Any] = field(default_factory=dict)
    source: Mapping[str, str] = field(default_factory=dict)

    def hw_args(self) -> list[str]:
        """``["-hwaccel", name]`` placed before ``-i``, or ``[]`` for software decode."""
        return ["-hwaccel", self.hwaccel] if self.hwaccel else []

    def vcodec_args(self, codec: str, bitrate_k: int) -> list[str]:
        """``-c:v <codec>`` plus the YAML ``encoder_args`` template with ``{bitrate_k}`` substituted."""
        template = self.encoder_args.get(codec, ())
        return ["-c:v", codec, *(a.replace("{bitrate_k}", str(int(bitrate_k))) for a in template)]

    def to_dict(self) -> dict[str, Any]:
        return _plain(dataclasses.asdict(self))

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=2)


def _plain(value: Any) -> Any:
    """Recursively convert tuples/mappings to JSON-friendly lists/dicts (keys sorted at dump time)."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


# --------------------------------------------------------------------------------------------------
# Built-in tables (mirrored in configs/hardware_profiles.yaml; tests assert they resolve identically)
# --------------------------------------------------------------------------------------------------
_ECO_TIER: dict[str, Any] = {
    "ingest_workers_max": 1, "ffmpeg_threads": "auto", "score_threads": 2, "prefetch_depth": 1,
    "max_prefetch_gb": 6.0, "min_free_disk_gb": 10.0, "download_parallel_files": 1, "download_streams": 2,
    "fanout_max_outputs": 2, "bridge_gap_windows": 2, "index_decode": "auto", "vlm_batch_size": 1,
    "gpu_overlap": False, "render_chunks": 1, "ingest_mode": "proxy_first",
}

BUILTIN_DOC: dict[str, Any] = {
    "schema": SCHEMA,
    "selection": {
        "workstation_max": {"min_ram_gb": 56, "min_perf_cores": 10, "require_hw_hevc": True, "require_strong_media": True},
        "pro_m4": {"min_ram_gb": 22, "min_perf_cores": 8, "require_hw_hevc": True},
        "balanced": {"min_ram_gb": 20, "min_perf_cores": 4, "require_hw_any": True},
        "eco": {},
        "demote_on_battery": True,
    },
    "safety": {"clamp": True, "os_reserve_gb": 6.0, "gpu_reserve_gb": 6.0, "worker_ram_gb": 4.0, "output_reserve_gb": 3.0},
    "codecs": {
        "darwin": {"hwaccel": ["videotoolbox", "none"],
                   "extract": ["hevc_videotoolbox", "h264_videotoolbox", "libx264"],
                   "render": ["h264_videotoolbox", "libx264"]},
        "linux": {"hwaccel": ["cuda", "vaapi", "qsv", "none"],
                  "extract": ["hevc_nvenc", "hevc_vaapi", "hevc_qsv", "h264_nvenc", "h264_vaapi", "libx264"],
                  "render": ["h264_nvenc", "h264_vaapi", "h264_qsv", "libx264"]},
        "windows": {"hwaccel": ["cuda", "d3d11va", "qsv", "none"],
                    "extract": ["hevc_nvenc", "hevc_amf", "hevc_qsv", "h264_nvenc", "h264_amf", "libx264"],
                    "render": ["h264_nvenc", "h264_amf", "h264_qsv", "libx264"]},
        "encoder_args": {
            "hevc_videotoolbox": ["-b:v", "{bitrate_k}k", "-tag:v", "hvc1"],
            "h264_videotoolbox": ["-b:v", "{bitrate_k}k", "-pix_fmt", "yuv420p"],
            "hevc_nvenc": ["-preset", "p5", "-b:v", "{bitrate_k}k", "-tag:v", "hvc1"],
            "h264_nvenc": ["-preset", "p5", "-b:v", "{bitrate_k}k", "-pix_fmt", "yuv420p"],
            "hevc_vaapi": ["-b:v", "{bitrate_k}k"],
            "libx264": ["-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p"],
        },
    },
    "tiers": {
        "eco": dict(_ECO_TIER),
        "balanced": {**_ECO_TIER, "ingest_workers_max": 1, "score_threads": 4, "prefetch_depth": 1, "max_prefetch_gb": 8.0,
                     "download_streams": 4, "fanout_max_outputs": 4, "bridge_gap_windows": 1, "vlm_batch_size": 2,
                     "render_chunks": 2},
        "pro_m4": {**_ECO_TIER, "ingest_workers_max": 3, "score_threads": 4, "prefetch_depth": 2, "max_prefetch_gb": 16.0,
                   "download_parallel_files": 2, "download_streams": 4, "fanout_max_outputs": 6, "bridge_gap_windows": 1,
                   "vlm_batch_size": 4, "gpu_overlap": True, "render_chunks": 2},
        "workstation_max": {**_ECO_TIER, "ingest_workers_max": 6, "score_threads": 8, "prefetch_depth": 4, "max_prefetch_gb": 48.0,
                            "min_free_disk_gb": 20.0, "download_parallel_files": 4, "download_streams": 8,
                            "fanout_max_outputs": 8, "bridge_gap_windows": 0, "vlm_batch_size": 8, "gpu_overlap": True,
                            "render_chunks": 4},
    },
    "machines": [
        {"match": {"cpu_brand": "Apple M4 Pro*"}, "tier": "pro_m4", "set": {"ingest_workers": 2},
         "probe": {"encode_engines": 1, "decode_engines": 1}},
    ],
    "overrides": {},
}

# name -> (kind, argument). kinds: int / float / bool / choice / int_or_auto / path
KNOB_SPECS: dict[str, tuple[str, Any]] = {
    "ingest_workers": ("int", 1),
    "ffmpeg_threads": ("int_or_auto", 1),
    "score_threads": ("int", 1),
    "prefetch_depth": ("int", 0),
    "max_prefetch_gb": ("float", 0.0),
    "min_free_disk_gb": ("float", 0.0),
    "download_parallel_files": ("int", 1),
    "download_streams": ("int", 1),
    "fanout_max_outputs": ("int", 1),
    "bridge_gap_windows": ("int", 0),
    "index_decode": ("choice", ("auto", "keyframes", "full")),
    "vlm_batch_size": ("int", 1),
    "gpu_overlap": ("bool", None),
    "render_chunks": ("int", 1),
    "ingest_mode": ("choice", ("proxy_first", "full_masters")),
    "scratch_root": ("path", None),
}
_TIER_ONLY_KEYS = {"ingest_workers_max"}
_TIER_KEYS = (set(KNOB_SPECS) - {"ingest_workers", "scratch_root"}) | _TIER_ONLY_KEYS
_TOP_KEYS = {"schema", "selection", "safety", "codecs", "tiers", "machines", "overrides"}
_SAFETY_KEYS = {"clamp", "os_reserve_gb", "gpu_reserve_gb", "worker_ram_gb", "output_reserve_gb"}
_RULE_KEYS = {"min_ram_gb", "min_perf_cores", "require_hw_hevc", "require_hw_any", "require_strong_media"}
_MACHINE_PROBE_KEYS = {"encode_engines", "decode_engines", "perf_cores"}


# --------------------------------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------------------------------
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def _check(key: str, value: Any) -> Any:
    """Validate and coerce one knob value; raise ``HardwareProfileError`` naming the key on failure."""
    kind, arg = KNOB_SPECS[key]

    def bad(hint: str) -> HardwareProfileError:
        return HardwareProfileError(f"hardware profile knob {key!r}: {value!r} is invalid ({hint})")

    if kind in ("int", "int_or_auto"):
        if kind == "int_or_auto" and isinstance(value, str) and value.strip().lower() == "auto":
            return "auto"
        if isinstance(value, bool):
            raise bad("expected an integer")
        try:
            num = int(value)
        except (TypeError, ValueError) as exc:
            raise bad(f"expected an integer{' or auto' if kind == 'int_or_auto' else ''}") from exc
        if isinstance(value, float) and value != num:
            raise bad("expected an integer")
        if num < arg:
            raise bad(f"must be >= {arg}")
        return num
    if kind == "float":
        if isinstance(value, bool):
            raise bad("expected a number")
        try:
            num_f = float(value)
        except (TypeError, ValueError) as exc:
            raise bad("expected a number") from exc
        if num_f < arg:
            raise bad(f"must be >= {arg:g}")
        return num_f
    if kind == "bool":
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.strip().lower() in _TRUE | _FALSE:
            return value.strip().lower() in _TRUE
        raise bad("expected true or false")
    if kind == "choice":
        if value not in arg:
            raise bad(f"allowed: {', '.join(arg)}")
        return value
    if kind == "path":
        if value is None or value == "":
            return None
        return str(value)
    raise HardwareProfileError(f"internal: unknown knob kind {kind!r}")  # pragma: no cover


def _truthy(raw: Optional[str]) -> bool:
    return bool(raw) and str(raw).strip().lower() in _TRUE


def _validate_doc(raw: Mapping[str, Any], where: str) -> dict[str, Any]:
    """Merge a user YAML document over the built-in table, validating every key on the way."""
    doc = copy.deepcopy(BUILTIN_DOC)
    unknown = set(raw) - _TOP_KEYS
    if unknown:
        raise HardwareProfileError(f"{where}: unknown top-level key(s) {sorted(unknown)}; allowed {sorted(_TOP_KEYS)}")
    if "schema" in raw and raw["schema"] != SCHEMA:
        raise HardwareProfileError(f"{where}: schema must be {SCHEMA!r}, got {raw['schema']!r}")

    if "selection" in raw:
        sel = raw["selection"] or {}
        for name, rule in sel.items():
            if name == "demote_on_battery":
                if not isinstance(rule, bool):
                    raise HardwareProfileError(f"{where}: selection.demote_on_battery must be true or false")
                doc["selection"][name] = rule
                continue
            if name not in TIERS:
                raise HardwareProfileError(f"{where}: selection has unknown tier {name!r}; allowed {list(TIERS)}")
            rule = rule or {}
            bad_rule = set(rule) - _RULE_KEYS
            if bad_rule:
                raise HardwareProfileError(f"{where}: selection.{name} has unknown key(s) {sorted(bad_rule)}")
            doc["selection"][name] = dict(rule)

    if "safety" in raw:
        for key, val in (raw["safety"] or {}).items():
            if key not in _SAFETY_KEYS:
                raise HardwareProfileError(f"{where}: safety has unknown key {key!r}; allowed {sorted(_SAFETY_KEYS)}")
            if key == "clamp":
                if not isinstance(val, bool):
                    raise HardwareProfileError(f"{where}: safety.clamp must be true or false")
                doc["safety"][key] = val
            else:
                if isinstance(val, bool) or not isinstance(val, (int, float)) or val < 0:
                    raise HardwareProfileError(f"{where}: safety.{key} must be a number >= 0, got {val!r}")
                doc["safety"][key] = float(val)

    if "codecs" in raw:
        for key, val in (raw["codecs"] or {}).items():
            if key == "encoder_args":
                for enc, args in (val or {}).items():
                    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
                        raise HardwareProfileError(f"{where}: codecs.encoder_args.{enc} must be a list of strings")
                    doc["codecs"]["encoder_args"][enc] = list(args)
            elif key in _PLATFORM_KEY.values():
                if not isinstance(val, dict):
                    raise HardwareProfileError(f"{where}: codecs.{key} must be a mapping")
                for stage in ("hwaccel", "extract", "render"):
                    if stage in val:
                        lst = val[stage]
                        if not isinstance(lst, list) or not all(isinstance(x, str) for x in lst):
                            raise HardwareProfileError(f"{where}: codecs.{key}.{stage} must be a list of names")
                        doc["codecs"][key][stage] = list(lst)
            else:
                raise HardwareProfileError(f"{where}: codecs has unknown key {key!r}")

    if "tiers" in raw:
        for name, cfg in (raw["tiers"] or {}).items():
            if name not in TIERS:
                raise HardwareProfileError(f"{where}: tiers has unknown tier {name!r}; allowed {list(TIERS)}")
            cfg = cfg or {}
            for key in cfg:
                if key not in _TIER_KEYS:
                    raise HardwareProfileError(f"{where}: tiers.{name} has unknown knob {key!r}")
            checked = {k: _check(k, v) for k, v in cfg.items() if k in KNOB_SPECS}
            if "ingest_workers_max" in cfg:
                checked["ingest_workers_max"] = _check("ingest_workers", cfg["ingest_workers_max"])
            doc["tiers"][name] = {**doc["tiers"][name], **checked}

    if "machines" in raw:
        machines = raw["machines"] or []
        if not isinstance(machines, list):
            raise HardwareProfileError(f"{where}: machines must be a list")
        for i, entry in enumerate(machines):
            if set(entry) - {"match", "tier", "set", "probe"}:
                raise HardwareProfileError(f"{where}: machines[{i}] has unknown key(s) {sorted(set(entry) - {'match', 'tier', 'set', 'probe'})}")
            if set((entry.get("match") or {})) - {"cpu_brand", "os"}:
                raise HardwareProfileError(f"{where}: machines[{i}].match allows only cpu_brand and os")
            if "tier" in entry and entry["tier"] not in TIERS:
                raise HardwareProfileError(f"{where}: machines[{i}].tier {entry['tier']!r} not in {list(TIERS)}")
            for key, val in (entry.get("set") or {}).items():
                if key not in KNOB_SPECS:
                    raise HardwareProfileError(f"{where}: machines[{i}].set has unknown knob {key!r}")
                _check(key, val)
            if set(entry.get("probe") or {}) - _MACHINE_PROBE_KEYS:
                raise HardwareProfileError(f"{where}: machines[{i}].probe allows {sorted(_MACHINE_PROBE_KEYS)}")
        doc["machines"] = machines

    if "overrides" in raw:
        checked_overrides: dict[str, Any] = {}
        for key, val in (raw["overrides"] or {}).items():
            if key not in KNOB_SPECS:
                raise HardwareProfileError(f"{where}: overrides has unknown knob {key!r}")
            checked_overrides[key] = _check(key, val)
        doc["overrides"] = checked_overrides
    return doc


def load_profiles_yaml(path: Path | str | None = None) -> dict[str, Any]:
    """Return the validated, merged profile document. A missing file is not an error: the built-in table is used."""
    target = Path(path).expanduser() if path else DEFAULT_YAML
    raw: Any = {}
    if target.exists():
        try:
            raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise HardwareProfileError(f"{target}: invalid YAML: {exc}") from exc
        if not isinstance(raw, dict):
            raise HardwareProfileError(f"{target}: top level must be a mapping")
    return _validate_doc(raw, str(target))


# --------------------------------------------------------------------------------------------------
# Probes
# --------------------------------------------------------------------------------------------------
def default_runner(cmd: Sequence[str], timeout_s: float = PROBE_TIMEOUT_S) -> tuple[int, str, str]:
    """Run a command with stdin closed and a hard timeout. Never raises."""
    try:
        res = subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout_s, stdin=subprocess.DEVNULL)
        return res.returncode, res.stdout or "", res.stderr or ""
    except subprocess.TimeoutExpired:
        return 124, "", f"timeout after {timeout_s}s"
    except (OSError, ValueError) as exc:
        return 127, "", str(exc)


def _guarded(run: Runner) -> Runner:
    """Belt and braces: even a misbehaving runner that raises must not escape a probe."""
    def call(cmd: Sequence[str], timeout_s: float = PROBE_TIMEOUT_S) -> tuple[int, str, str]:
        try:
            return run(cmd, timeout_s)
        except Exception as exc:  # noqa: BLE001
            return 127, "", f"{type(exc).__name__}: {exc}"
    return call


def _read_text(path: str) -> Optional[str]:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _nearest_existing(path: Path) -> Path:
    p = Path(path).expanduser()
    while not p.exists() and p != p.parent:
        p = p.parent
    return p


def _apple_parse(brand: str) -> tuple[Optional[str], Optional[str]]:
    m = re.search(r"Apple (M\d+)(?: (Pro|Max|Ultra))?", brand or "")
    if not m:
        return None, None
    return m.group(1), (m.group(2) or "base").lower()


_APPLE_ENGINES = {"base": (1, 1), "pro": (1, 1), "max": (2, 1), "ultra": (4, 2)}


def _safe_call(errors: list[str], label: str, fn: Callable[[], Any], default: Any) -> Any:
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - probes must never raise
        errors.append(f"{label}: {type(exc).__name__}: {exc}"[:240])
        return default


def _cpu_block(system: str, run: Runner, reader: Callable[[str], Optional[str]], errors: list[str]) -> tuple[str, int, int, int]:
    """Return (brand, physical_cores, perf_cores, logical_cores) with sensible fallbacks."""
    logical = os.cpu_count() or 1
    if system == "Darwin":
        def sysctl(key: str) -> str:
            rc, out, err = run(["sysctl", "-n", key], PROBE_TIMEOUT_S)
            if rc != 0 or not out.strip():
                raise RuntimeError(f"sysctl {key} rc={rc} {err.strip()[:80]}")
            return out.strip()
        brand = _safe_call(errors, "cpu_brand", lambda: sysctl("machdep.cpu.brand_string"), "")
        physical = _safe_call(errors, "physical_cores", lambda: int(sysctl("hw.physicalcpu")), logical)
        perf = _safe_call(errors, "perf_cores", lambda: int(sysctl("hw.perflevel0.physicalcpu")), physical)
        return brand, physical, perf, logical
    if system == "Linux":
        text = reader("/proc/cpuinfo") or ""
        m = re.search(r"model name\s*:\s*(.+)", text)
        brand = m.group(1).strip() if m else ""
        if not brand:
            errors.append("cpu_brand: /proc/cpuinfo has no 'model name'")
        pairs = set(re.findall(r"physical id\s*:\s*(\d+)\s*\n.*?core id\s*:\s*(\d+)", text, flags=re.S))
        physical = len(pairs) or max(1, logical // 2)
        affinity = getattr(os, "sched_getaffinity", None)
        logical = len(affinity(0)) if affinity else logical
        return brand, physical, physical, logical
    # Windows: wmic first (platform.processor() is often a bare architecture string there), then the stdlib.
    rc, out, _ = run(["wmic", "cpu", "get", "name", "/value"], PROBE_TIMEOUT_S)
    m = re.search(r"Name=(.+)", out or "")
    brand = m.group(1).strip() if (rc == 0 and m) else (platform.processor() or "")
    rc, out, _ = run(["wmic", "cpu", "get", "NumberOfCores", "/value"], PROBE_TIMEOUT_S)
    m = re.search(r"NumberOfCores=(\d+)", out or "")
    physical = int(m.group(1)) if (rc == 0 and m) else max(1, logical // 2)
    return brand, physical, physical, logical


def _memory_gb(system: str, run: Runner, reader: Callable[[str], Optional[str]]) -> float:
    if system == "Darwin":
        rc, out, err = run(["sysctl", "-n", "hw.memsize"], PROBE_TIMEOUT_S)
        if rc != 0 or not out.strip():
            raise RuntimeError(f"hw.memsize rc={rc} {err.strip()[:80]}")
        return int(out.strip()) / 2**30
    if system == "Linux":
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
        cg = (reader("/sys/fs/cgroup/memory.max") or "").strip()
        if cg.isdigit():
            total = min(total, int(cg) / 2**30)
        return total
    # Windows: GlobalMemoryStatusEx via ctypes, then wmic. Either path may be missing off Windows.
    try:
        import ctypes

        class _MemStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        stat = _MemStatus()
        stat.dwLength = ctypes.sizeof(_MemStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
            return stat.ullTotalPhys / 2**30
    except Exception:  # noqa: BLE001 - not on Windows, or ctypes unavailable
        pass
    rc, out, _ = run(["wmic", "computersystem", "get", "TotalPhysicalMemory", "/value"], PROBE_TIMEOUT_S)
    m = re.search(r"TotalPhysicalMemory=(\d+)", out or "")
    if rc != 0 or not m:
        raise RuntimeError("no memory source succeeded")
    return int(m.group(1)) / 2**30


def _on_battery(system: str, run: Runner, reader: Callable[[str], Optional[str]]) -> Optional[bool]:
    if system == "Darwin":
        rc, out, _ = run(["pmset", "-g", "batt"], PROBE_TIMEOUT_S)
        if rc != 0:
            return None
        if "Battery Power" in out:
            return True
        return False if "AC Power" in out else None
    if system == "Linux":
        states = [(reader(p) or "").strip() for p in glob.glob("/sys/class/power_supply/AC*/online")]
        states = [s for s in states if s in ("0", "1")]
        return None if not states else all(s == "0" for s in states)
    rc, out, _ = run(["wmic", "path", "Win32_Battery", "get", "BatteryStatus", "/value"], PROBE_TIMEOUT_S)
    if rc != 0:
        return None
    if "BatteryStatus=1" in out:
        return True
    return False if "BatteryStatus=2" in out else None


def _gpu(system: str, run: Runner, apple_chip: Optional[str], brand: str, ram_gb: float) -> tuple[str, str, float]:
    """Return (vendor, name, vram_gb). Vendor is one of apple | nvidia | intel | amd | none | unknown."""
    if apple_chip:
        return "apple", brand or apple_chip, ram_gb
    if system in ("Linux", "Windows"):
        rc, out, _ = run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], PROBE_TIMEOUT_S)
        if rc == 0 and out.strip():
            first = out.strip().splitlines()[0]
            name, _, mem = first.partition(",")
            try:
                vram = float(mem.strip()) / 1024.0
            except ValueError:
                vram = 0.0
            return "nvidia", name.strip(), vram
        if system == "Linux" and os.path.exists(VAAPI_DEVICE):
            rc, out, _ = run(["vainfo"], PROBE_TIMEOUT_S)
            text = out or ""
            if "Intel" in text:
                return "intel", "Intel VAAPI", 0.0
            if "AMD" in text or "Mesa" in text:
                return "amd", "AMD VAAPI", 0.0
            return "unknown", "VAAPI device", 0.0
    return "none", "", 0.0


def _engines(apple_variant: Optional[str], gpu_vendor: str, gpu_vram: float) -> tuple[int, int]:
    if apple_variant:
        return _APPLE_ENGINES.get(apple_variant, (1, 1))
    if gpu_vendor == "nvidia":
        return (1, 1) if gpu_vram < 12.0 else (2, 1)
    return (1, 1)


def _ffmpeg_filters(run: Runner, errors: list[str]) -> tuple[bool, tuple[str, ...]]:
    rc, out, err = run(["ffmpeg", "-hide_banner", "-filters"], PROBE_TIMEOUT_S)
    if rc != 0:
        errors.append(f"ffmpeg_filters: rc={rc} {err.strip()[:120]}")
        return False, ()
    names = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] not in ("Filters:", "Filters") and not parts[0].startswith("-"):
            names.add(parts[1])
    missing = tuple(f for f in REQUIRED_FILTERS if f not in names)
    return not missing, missing


def _smoke_encoders(run: Runner, candidates: Sequence[str], errors: list[str]) -> tuple[str, ...]:
    ok: list[str] = []
    for enc in candidates:
        pre: list[str] = []
        post: list[str] = []
        if enc.endswith("_vaapi"):
            pre = ["-vaapi_device", VAAPI_DEVICE]
            post = ["-vf", "format=nv12,hwupload"]
        cmd = ["ffmpeg", "-nostdin", "-v", "error", *pre, "-f", "lavfi", "-i", SMOKE_SRC, "-frames:v", "8",
               *post, "-c:v", enc, "-f", "null", "-"]
        rc, _, _ = run(cmd, PROBE_TIMEOUT_S)
        if rc == 0:
            ok.append(enc)
    return tuple(ok)


_HWACCEL_PRE = {
    "videotoolbox": ["-hwaccel", "videotoolbox"],
    "cuda": ["-hwaccel", "cuda"],
    "qsv": ["-hwaccel", "qsv"],
    "d3d11va": ["-hwaccel", "d3d11va"],
    "vaapi": ["-hwaccel", "vaapi", "-vaapi_device", VAAPI_DEVICE],
}


def _smoke_hwaccels(run: Runner, names: Sequence[str], errors: list[str]) -> tuple[str, ...]:
    """Encode a short H.264 sample once, then try to decode it with each hardware accelerator."""
    names = [n for n in names if n in _HWACCEL_PRE]
    if not names:
        return ()
    with tempfile.TemporaryDirectory(prefix="vidx_hwprobe_") as tmp:
        sample = Path(tmp) / "sample.mp4"
        rc, _, err = run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30",
                          "-frames:v", "15", "-c:v", "libx264", "-y", str(sample)], PROBE_TIMEOUT_S)
        if rc != 0:
            errors.append(f"hwaccel_sample: rc={rc} {err.strip()[:120]}")
            return ()
        ok = []
        for name in names:
            rc, _, _ = run(["ffmpeg", "-nostdin", "-v", "error", *_HWACCEL_PRE[name], "-i", str(sample), "-frames:v", "8",
                            "-f", "null", "-"], PROBE_TIMEOUT_S)
            if rc == 0:
                ok.append(name)
        return tuple(ok)


def _static_fields(run: Runner, system: str, reader: Callable[[str], Optional[str]], ffmpeg: Optional[str],
                   doc: Mapping[str, Any], smoke: bool, errors: list[str]) -> dict[str, Any]:
    """Everything that is expensive to probe and safe to cache (free space and battery are always re-read)."""
    brand, physical, perf, logical = _cpu_block(system, run, reader, errors)
    ram = _safe_call(errors, "ram_gb", lambda: _memory_gb(system, run, reader), 0.0)
    chip, variant = _apple_parse(brand) if system == "Darwin" else (None, None)
    vendor, gpu_name, vram = _gpu(system, run, chip, brand, ram)
    enc_eng, dec_eng = _engines(variant, vendor, vram)
    plat = _PLATFORM_KEY.get(system, "linux")
    codecs = doc["codecs"][plat]
    static: dict[str, Any] = {
        "os": system, "arch": platform.machine(), "cpu_brand": brand,
        "apple_chip": chip, "apple_variant": variant,
        "logical_cores": logical, "physical_cores": physical, "perf_cores": perf, "ram_gb": round(float(ram), 2),
        "gpu_vendor": vendor, "gpu_name": gpu_name, "gpu_vram_gb": round(float(vram), 2),
        "encode_engines": enc_eng, "decode_engines": dec_eng,
        "hwaccels": (), "encoders_ok": (), "filters_ok": False, "ffmpeg_version": "", "filters_missing": (),
    }
    if ffmpeg is None:
        errors.append("ffmpeg_not_found: install FFmpeg (brew install ffmpeg / apt install ffmpeg)")
        return static
    rc, out, err = run(["ffmpeg", "-hide_banner", "-version"], PROBE_TIMEOUT_S)
    static["ffmpeg_version"] = (out.splitlines()[0] if rc == 0 and out else "")
    if rc != 0:
        errors.append(f"ffmpeg_version: rc={rc} {err.strip()[:120]}")
    filters_ok, missing = _ffmpeg_filters(run, errors)
    static["filters_ok"] = filters_ok
    static["filters_missing"] = missing
    if smoke and not missing:
        candidates = list(dict.fromkeys([*codecs["extract"], *codecs["render"], "libx264"]))
        static["encoders_ok"] = _smoke_encoders(run, candidates, errors)
        static["hwaccels"] = _smoke_hwaccels(run, codecs["hwaccel"], errors)
    return static


def _free_gb(paths: Mapping[str, Path], errors: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, path in paths.items():
        out[name] = round(_safe_call(errors, f"free_gb.{name}",
                                     lambda p=path: shutil.disk_usage(_nearest_existing(Path(p))).free / 2**30, 0.0), 2)
    return out


def _cache_key(system: str, ffmpeg: Optional[str]) -> str:
    mtime = 0
    if ffmpeg:
        with contextlib.suppress(OSError):
            mtime = int(os.stat(ffmpeg).st_mtime)
    return f"{platform.node()}|{system}|{platform.release()}|{ffmpeg or ''}|{mtime}"


def _cache_read(path: Path, key: str) -> Optional[dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        entry = data.get(key)
    except (OSError, ValueError, AttributeError):
        return None
    if not entry or time.time() - float(entry.get("saved_at", 0.0)) > CACHE_TTL_S:
        return None
    return entry.get("probe")


def _cache_write(path: Path, key: str, static: Mapping[str, Any]) -> None:
    with contextlib.suppress(OSError, ValueError):
        data = {}
        if path.exists():
            with contextlib.suppress(ValueError):
                data = json.loads(path.read_text(encoding="utf-8"))
        data = {k: v for k, v in data.items() if isinstance(v, dict)}  # drop anything malformed
        data[key] = {"saved_at": time.time(), "probe": dict(static)}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, sort_keys=True, indent=2), encoding="utf-8")


def probe_hardware(
    *,
    run: Runner = default_runner,
    paths: Mapping[str, Path] | None = None,
    smoke: bool = True,
    use_cache: bool = True,
    system: str | None = None,
    reader: Callable[[str], Optional[str]] = _read_text,
    ffmpeg: str | None = None,
    cache_path: Path | str | None = None,
    yaml_path: Path | str | None = None,
) -> HardwareProbe:
    """Probe this machine. Never raises; failures land in ``probe_errors``.

    ``ffmpeg`` overrides the binary lookup (tests). The static part is cached for 7 days keyed by host, OS, the
    ffmpeg path and its mtime; ``free_gb`` and ``on_battery`` are always re-read. ``VIDX_HW_REPROBE=1`` bypasses the cache.
    """
    errors: list[str] = []
    run = _guarded(run)
    system = system or platform.system()
    doc = _safe_call(errors, "profiles_yaml", lambda: load_profiles_yaml(yaml_path), copy.deepcopy(BUILTIN_DOC))
    ff = ffmpeg if ffmpeg is not None else shutil.which("ffmpeg")
    default_paths = {"scratch": Path(tempfile.gettempdir()), "project": Path.cwd(), "output": Path.cwd()}
    free = _free_gb(dict(paths) if paths is not None else default_paths, errors)
    battery = _safe_call(errors, "on_battery", lambda: _on_battery(system, run, reader), None)

    cache_file = Path(cache_path) if cache_path else DEFAULT_CACHE
    key = _cache_key(system, ff)
    static: Optional[dict[str, Any]] = None
    if use_cache and not _truthy(os.environ.get("VIDX_HW_REPROBE")):
        cached = _cache_read(cache_file, key)
        if cached is not None:
            static = cached
    if static is None:
        static_errors: list[str] = []
        static = _static_fields(run, system, reader, ff, doc, smoke, static_errors)
        errors.extend(static_errors)
        if use_cache and not static_errors:
            _cache_write(cache_file, key, static)
    return HardwareProbe(
        os=system, arch=str(static["arch"]), cpu_brand=str(static["cpu_brand"]),
        apple_chip=static["apple_chip"], apple_variant=static["apple_variant"],
        logical_cores=int(static["logical_cores"]), physical_cores=int(static["physical_cores"]),
        perf_cores=int(static["perf_cores"]), ram_gb=float(static["ram_gb"]),
        gpu_vendor=str(static["gpu_vendor"]), gpu_name=str(static["gpu_name"]), gpu_vram_gb=float(static["gpu_vram_gb"]),
        encode_engines=int(static["encode_engines"]), decode_engines=int(static["decode_engines"]),
        hwaccels=tuple(static["hwaccels"]), encoders_ok=tuple(static["encoders_ok"]),
        filters_ok=bool(static["filters_ok"]), ffmpeg_version=str(static["ffmpeg_version"]),
        on_battery=battery, free_gb=free, probe_errors=tuple(errors),
        filters_missing=tuple(static.get("filters_missing") or ()),
    )


# --------------------------------------------------------------------------------------------------
# Tier selection and resolution
# --------------------------------------------------------------------------------------------------
def _strong_media(probe: HardwareProbe) -> bool:
    return probe.apple_variant in ("max", "ultra") or probe.encode_engines >= 2 or (
        probe.gpu_vendor == "nvidia" and probe.gpu_vram_gb >= 12.0)


def select_tier(probe: HardwareProbe, selection: Mapping[str, Any] | None = None, *, ignore_battery: bool = False) -> str:
    """Pure: first matching tier wins (top-down); battery demotes one tier unless ignored."""
    sel = selection if selection is not None else BUILTIN_DOC["selection"]
    hw_hevc = any(e in probe.encoders_ok for e in HEVC_HW_ENCODERS)
    hw_any = any(e not in SOFTWARE_ENCODERS for e in probe.encoders_ok)
    strong = _strong_media(probe)
    chosen = "eco"
    for name in ("workstation_max", "pro_m4", "balanced"):
        rule = sel.get(name) or {}
        if probe.ram_gb < float(rule.get("min_ram_gb", 0)):
            continue
        if probe.perf_cores < int(rule.get("min_perf_cores", 0)):
            continue
        if rule.get("require_hw_hevc") and not hw_hevc:
            continue
        if rule.get("require_hw_any") and not hw_any:
            continue
        if rule.get("require_strong_media") and not strong:
            continue
        chosen = name
        break
    if probe.on_battery and sel.get("demote_on_battery", True) and not ignore_battery and chosen != "eco":
        chosen = TIERS[TIERS.index(chosen) - 1]
    return chosen


def _match_machine(probe: HardwareProbe, machines: Sequence[Mapping[str, Any]]) -> Optional[Mapping[str, Any]]:
    for entry in machines:
        match = entry.get("match") or {}
        if match.get("cpu_brand") and not fnmatch.fnmatch(probe.cpu_brand, str(match["cpu_brand"])):
            continue
        if match.get("os") and not fnmatch.fnmatch(probe.os, str(match["os"])):
            continue
        return entry
    return None


def _formula_workers(max_workers: int, probe: HardwareProbe, gpu_overlap: bool, safety: Mapping[str, Any]) -> int:
    reserve = float(safety["os_reserve_gb"]) + (float(safety["gpu_reserve_gb"]) if gpu_overlap else 0.0)
    by_ram = int((probe.ram_gb - reserve) // float(safety["worker_ram_gb"]))
    by_cores = probe.perf_cores // 3
    by_engines = max(2, 2 * probe.encode_engines)
    return max(1, min(int(max_workers), by_ram, by_cores, by_engines))


def _parse_env_value(knob: str, raw: str) -> Any:
    return _check(knob, raw.strip())


def resolve_profile(
    probe: HardwareProbe,
    *,
    yaml_path: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    cli: Mapping[str, Any] | None = None,
) -> HardwareProfile:
    """Pure apart from the optional YAML read. Applies the five override layers and records each winner in ``source``."""
    if probe.filters_missing:
        raise HardwareProfileError(
            f"ffmpeg is missing required filter(s) {', '.join(probe.filters_missing)}: install an FFmpeg build with "
            "libavfilter v360/hstack/split/sendcmd/trim (e.g. brew install ffmpeg, apt install ffmpeg)")
    env = os.environ if env is None else env
    cli = {k: v for k, v in dict(cli or {}).items() if v is not None}
    doc = load_profiles_yaml(yaml_path or env.get("VIDX_HW_PROFILE_YAML") or None)
    plat = _PLATFORM_KEY.get(probe.os, "linux")
    machine = _match_machine(probe, doc["machines"])
    if machine and machine.get("probe"):
        probe = dataclasses.replace(probe, **{k: int(v) for k, v in machine["probe"].items()})

    tier = select_tier(probe, doc["selection"], ignore_battery=_truthy(env.get("VIDX_HW_IGNORE_BATTERY")))
    tier_src = "auto"
    if machine and machine.get("tier"):
        tier, tier_src = str(machine["tier"]), "yaml:machines"
    forced = env.get("VIDX_HW_TIER") or env.get("MOMENTIQ_PROFILE")
    if forced:
        tier, tier_src = _check_tier(forced), "env"
    if cli.get("tier"):
        tier, tier_src = _check_tier(str(cli["tier"])), "cli"

    values: dict[str, Any] = {}
    source: dict[str, str] = {}
    for knob, val in _ECO_TIER.items():  # layer 1: built-in defaults in code
        if knob in KNOB_SPECS:
            values[knob], source[knob] = val, "builtin"
    tier_vals = {**doc["tiers"]["eco"], **doc["tiers"][tier]}  # layer 2: YAML tier (omitted keys inherit eco)
    for knob, val in tier_vals.items():
        if knob in KNOB_SPECS:
            values[knob], source[knob] = val, "yaml:tiers"
    values["ingest_workers"] = _formula_workers(int(tier_vals["ingest_workers_max"]), probe,
                                                bool(tier_vals["gpu_overlap"]), doc["safety"])
    source["ingest_workers"] = "formula"
    if machine:  # layer 3: machines[*].set
        for knob, val in (machine.get("set") or {}).items():
            values[knob], source[knob] = _check(knob, val), "yaml:machines"
    for knob, val in doc["overrides"].items():  # layer 4: global overrides
        values[knob], source[knob] = val, "yaml:overrides"
    for knob in KNOB_SPECS:  # layer 5: environment
        raw = env.get(f"VIDX_HW_{knob.upper()}")
        if raw is not None and raw.strip() != "":
            values[knob], source[knob] = _parse_env_value(knob, raw), "env"
    for knob in KNOB_SPECS:  # layer 6: CLI
        if knob in cli:
            values[knob], source[knob] = _check(knob, cli[knob]), "cli"
    if cli.get("full_masters"):
        values["ingest_mode"], source["ingest_mode"] = "full_masters", "cli"
    if values["ffmpeg_threads"] == "auto":
        values["ffmpeg_threads"] = max(2, probe.perf_cores // max(1, int(values["ingest_workers"])))
        source["ffmpeg_threads"] = "formula"

    cod = doc["codecs"][plat]
    avail = set(probe.encoders_ok)
    hwaccel = next((h for h in cod["hwaccel"] if h != "none" and h in probe.hwaccels), None)
    extract_ok = [e for e in cod["extract"] if e in avail]
    render_ok = tuple(e for e in cod["render"] if e in avail) or ("libx264",)
    for knob in ("hwaccel", "extract_vcodec", "render_vcodecs"):
        source[knob] = "probe"
    source["tier"] = tier_src
    return HardwareProfile(
        tier=tier,
        hwaccel=hwaccel,
        extract_vcodec=extract_ok[0] if extract_ok else "libx264",
        extract_vcodec_fallbacks=tuple(extract_ok[1:]),
        render_vcodecs=render_ok,
        gpu_backend="mlx" if probe.gpu_vendor == "apple" else "none",
        ingest_workers=int(values["ingest_workers"]),
        ffmpeg_threads=int(values["ffmpeg_threads"]),
        score_threads=int(values["score_threads"]),
        prefetch_depth=int(values["prefetch_depth"]),
        max_prefetch_gb=float(values["max_prefetch_gb"]),
        min_free_disk_gb=float(values["min_free_disk_gb"]),
        download_parallel_files=int(values["download_parallel_files"]),
        download_streams=int(values["download_streams"]),
        fanout_max_outputs=int(values["fanout_max_outputs"]),
        bridge_gap_windows=int(values["bridge_gap_windows"]),
        index_decode=str(values["index_decode"]),
        vlm_batch_size=int(values["vlm_batch_size"]),
        gpu_overlap=bool(values["gpu_overlap"]),
        render_chunks=int(values["render_chunks"]),
        ingest_mode=str(values["ingest_mode"]),
        scratch_root=values.get("scratch_root"),
        encoder_args={k: tuple(v) for k, v in doc["codecs"]["encoder_args"].items()},
        safety=dict(doc["safety"]),
        source=dict(source),
    )


def _check_tier(name: str) -> str:
    if name not in TIERS:
        raise HardwareProfileError(f"hardware profile tier {name!r} is invalid (allowed: {', '.join(TIERS)})")
    return name


def clamp_to_runtime(
    profile: HardwareProfile,
    *,
    free_scratch_gb: float,
    largest_master_gb: float,
    ram_gb: float,
    clamp: bool = True,
) -> HardwareProfile:
    """Pure: shrink scratch/worker knobs to what this disk and RAM can hold right now.

    Order: (1) RAM bound on workers, (2) ``max_prefetch_gb`` <= free - floor - output reserve, (3) while
    ``(ingest_workers + prefetch_depth) x largest_master_gb > max_prefetch_gb`` drop prefetch first, then workers
    (never below one worker). Every change is recorded as ``clamp:ram`` or ``clamp:disk`` in ``source``.
    """
    if not (clamp and bool(profile.safety.get("clamp", True))):
        return profile
    safety = profile.safety
    src = dict(profile.source)
    workers, prefetch, max_prefetch = profile.ingest_workers, profile.prefetch_depth, profile.max_prefetch_gb

    reserve = float(safety["os_reserve_gb"]) + (float(safety["gpu_reserve_gb"]) if profile.gpu_overlap else 0.0)
    ram_bound = max(1, int((float(ram_gb) - reserve) // float(safety["worker_ram_gb"])))
    if workers > ram_bound:
        workers, src["ingest_workers"] = ram_bound, "clamp:ram"

    disk_cap = float(free_scratch_gb) - profile.min_free_disk_gb - float(safety["output_reserve_gb"])
    if max_prefetch > disk_cap:
        max_prefetch, src["max_prefetch_gb"] = max(0.0, disk_cap), "clamp:disk"
    largest = max(0.0, float(largest_master_gb))
    if largest > 0.0:
        while (workers + prefetch) * largest > max_prefetch + 1e-9 and prefetch > 0:
            prefetch -= 1
            src["prefetch_depth"] = "clamp:disk"
        while workers * largest > max_prefetch + 1e-9 and workers > 1:
            workers -= 1
            src["ingest_workers"] = "clamp:disk"
    return dataclasses.replace(profile, ingest_workers=workers, prefetch_depth=prefetch,
                               max_prefetch_gb=round(max_prefetch, 3), source=src)


def describe(profile: HardwareProfile, probe: HardwareProbe) -> str:
    """Human-readable summary: the machine, the tier, and each knob with the layer that set it."""
    lines = [
        f"machine : {probe.cpu_brand or probe.os} | {probe.perf_cores} perf / {probe.logical_cores} logical cores | "
        f"{probe.ram_gb:.1f} GB RAM | gpu {probe.gpu_vendor}",
        f"encoders: {', '.join(probe.encoders_ok) or 'none'} | hwaccel: {', '.join(probe.hwaccels) or 'none'}",
        f"tier    : {profile.tier}  (hwaccel={profile.hwaccel}, extract={profile.extract_vcodec})",
    ]
    for knob in sorted(KNOB_SPECS):
        val = getattr(profile, knob, None)
        lines.append(f"  {knob:<24} {val!s:<18} [{profile.source.get(knob, 'builtin')}]")
    if probe.probe_errors:
        lines.append("probe errors: " + "; ".join(probe.probe_errors))
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------
def build_profile(
    *, reprobe: bool = False, smoke: bool = True, yaml_path: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None, cli: Optional[Mapping[str, Any]] = None,
    run: Runner = default_runner,
) -> tuple[HardwareProbe, HardwareProfile]:
    """Probe, resolve, then apply the runtime clamps using this machine's scratch volume and RAM."""
    env = os.environ if env is None else env
    probe = probe_hardware(run=run, smoke=smoke, use_cache=not reprobe, yaml_path=yaml_path)
    profile = resolve_profile(probe, yaml_path=yaml_path, env=env, cli=cli)
    clamp_on = not _truthy(env.get("VIDX_HW_NO_CLAMP")) and not (cli or {}).get("no_hw_clamp")
    profile = clamp_to_runtime(profile, free_scratch_gb=float(probe.free_gb.get("scratch", 0.0)), largest_master_gb=0.0,
                               ram_gb=probe.ram_gb, clamp=clamp_on)
    return probe, profile


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m vidx.core.hardware_profile",
                                 description="Print the detected hardware profile (JSON by default).")
    ap.add_argument("--text", action="store_true", help="human-readable summary instead of JSON")
    ap.add_argument("--reprobe", action="store_true", help="ignore the 7-day probe cache")
    ap.add_argument("--no-smoke", action="store_true", help="skip encoder/hwaccel smoke tests (debugging only)")
    ap.add_argument("--hw-profile-yaml", default=None)
    ap.add_argument("--hw-tier", default=None, choices=TIERS)
    ap.add_argument("--ingest-workers", type=int, default=None)
    ap.add_argument("--render-chunks", type=int, default=None)
    ap.add_argument("--vlm-batch-size", type=int, default=None)
    ap.add_argument("--max-prefetch-gb", type=float, default=None)
    ap.add_argument("--min-free-disk-gb", type=float, default=None)
    ap.add_argument("--scratch-root", default=None)
    ap.add_argument("--full-masters", action="store_true")
    ap.add_argument("--no-hw-clamp", action="store_true")
    args = ap.parse_args(argv)
    cli: dict[str, Any] = {
        "tier": args.hw_tier, "ingest_workers": args.ingest_workers, "render_chunks": args.render_chunks,
        "vlm_batch_size": args.vlm_batch_size, "max_prefetch_gb": args.max_prefetch_gb,
        "min_free_disk_gb": args.min_free_disk_gb, "scratch_root": args.scratch_root,
        "full_masters": args.full_masters or None, "no_hw_clamp": args.no_hw_clamp or None,
    }
    try:
        probe, profile = build_profile(reprobe=args.reprobe, smoke=not args.no_smoke, yaml_path=args.hw_profile_yaml, cli=cli)
    except HardwareProfileError as exc:
        print(f"hardware profile error: {exc}", file=sys.stderr)
        return 2
    if args.text:
        print(describe(profile, probe))
    else:
        print(json.dumps({"probe": probe.to_dict(), "profile": profile.to_dict()}, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
