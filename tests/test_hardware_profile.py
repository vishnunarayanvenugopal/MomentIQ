"""v1.0 hardware auto-detection: tier selection, override precedence, encoder smoke ladder, probe resilience, clamps.

Every probe runs through a fake runner (no real ffmpeg, sysctl, nvidia-smi or network) and every cache write goes to
tmp_path, so these tests never touch ~/.cache and pass on any machine.
"""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional

import pytest

from vidx.core import hardware_profile as hp
from vidx.core.hardware_profile import (
    TIERS,
    HardwareProbe,
    HardwareProfileError,
    _apple_parse,
    _engines,
    clamp_to_runtime,
    describe,
    load_profiles_yaml,
    probe_hardware,
    resolve_profile,
    select_tier,
)

GiB = 2**30
ENV_EMPTY: dict[str, str] = {}
FILTERS_ALL = "\n".join(
    [
        "Filters:",
        "  T.. = Timeline support",
        " ... hstack          N->1 hstack",
        " ... split           1 input, N outputs",
        " ... sendcmd         Send commands",
        " ... trim            Pick one continuous section",
        " ... v360            Convert 360 projection",
        " ... scale           Scale the input video size",
    ]
)
ALL_CANDIDATES = (
    "hevc_videotoolbox", "h264_videotoolbox", "hevc_nvenc", "h264_nvenc", "hevc_vaapi", "h264_vaapi",
    "hevc_qsv", "h264_qsv", "hevc_amf", "h264_amf", "libx264",
)


class FakeRunner:
    """Answers each command by the longest key that appears in its joined text; anything unmatched fails (rc 127)."""

    def __init__(self, table: Mapping[str, tuple[int, str, str]]) -> None:
        self.table = dict(table)
        self.calls: list[tuple[str, ...]] = []

    def __call__(self, cmd, timeout_s: float = 5.0):
        self.calls.append(tuple(cmd))
        text = " ".join(cmd)
        matches = [k for k in self.table if k in text]
        if not matches:
            return 127, "", "not found"
        return self.table[max(matches, key=len)]

    def smoke_calls(self) -> list[tuple[str, ...]]:
        return [c for c in self.calls if "-f" in c and "null" in c or "-hwaccel" in c]


def host_table(
    *,
    system: str = "Darwin",
    brand: str = "Apple M4 Pro",
    perf: int = 8,
    physical: int = 12,
    mem_gib: float = 24,
    encoders: tuple[str, ...] = ("hevc_videotoolbox", "h264_videotoolbox", "libx264"),
    hwaccels: tuple[str, ...] = ("videotoolbox",),
    battery: Optional[bool] = None,
    filters: str = FILTERS_ALL,
    nvidia: Optional[str] = None,
) -> dict[str, tuple[int, str, str]]:
    """Command-key -> (rc, stdout, stderr) table describing one machine."""
    t: dict[str, tuple[int, str, str]] = {
        "-hide_banner -version": (0, "ffmpeg version 8.1 Copyright (c) 2000-2026\n", ""),
        "-hide_banner -filters": (0, filters, ""),
        "testsrc2=s=640x360": (0, "", ""),
    }
    for enc in ALL_CANDIDATES:
        t[f"-c:v {enc} -f null"] = (0, "", "") if enc in encoders else (1, "", "Unknown encoder")
    for hw in ("videotoolbox", "cuda", "vaapi", "qsv", "d3d11va"):
        t[f"-hwaccel {hw}"] = (0, "", "") if hw in hwaccels else (1, "", "hwaccel init failed")
    if system == "Darwin":
        t["sysctl -n machdep.cpu.brand_string"] = (0, brand + "\n", "")
        t["sysctl -n hw.physicalcpu"] = (0, f"{physical}\n", "")
        t["sysctl -n hw.perflevel0.physicalcpu"] = (0, f"{perf}\n", "")
        t["sysctl -n hw.memsize"] = (0, f"{int(mem_gib * GiB)}\n", "")
        pm = "Now drawing from 'Battery Power'" if battery else "Now drawing from 'AC Power'"
        t["pmset -g batt"] = (0, pm, "")
    if nvidia:
        t["nvidia-smi"] = (0, nvidia, "")
    return t


def run_probe(tmp_path: Path, table: Mapping[str, tuple[int, str, str]], *, system: str = "Darwin", **kw: Any) -> tuple[HardwareProbe, FakeRunner]:
    runner = FakeRunner(table)
    kw.setdefault("use_cache", False)
    probe = probe_hardware(run=runner, system=system, paths={"scratch": tmp_path}, ffmpeg="/fake/bin/ffmpeg",
                           cache_path=tmp_path / "cache.json", **kw)
    return probe, runner


def make_probe(**over: Any) -> HardwareProbe:
    """Hand-built probe for pure-function tests (M4 Pro, 24 GB, VideoToolbox)."""
    base: dict[str, Any] = dict(
        os="Darwin", arch="arm64", cpu_brand="Apple M4 Pro", apple_chip="M4", apple_variant="pro",
        logical_cores=12, physical_cores=12, perf_cores=8, ram_gb=24.0,
        gpu_vendor="apple", gpu_name="Apple M4 Pro", gpu_vram_gb=24.0, encode_engines=1, decode_engines=1,
        hwaccels=("videotoolbox",), encoders_ok=("hevc_videotoolbox", "h264_videotoolbox", "libx264"),
        filters_ok=True, ffmpeg_version="ffmpeg version 8.1", on_battery=False,
        free_gb={"scratch": 24.0, "project": 24.0, "output": 24.0}, probe_errors=(), filters_missing=(),
    )
    base.update(over)
    return HardwareProbe(**base)


def write_yaml(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


# ------------------------------------------------------------------------------------------------
# 1-7: tier selection on Apple Silicon (via the runner, so brand parsing and engine table run too)
# ------------------------------------------------------------------------------------------------
def test_m4_pro_24gb_is_pro_m4_with_two_workers(tmp_path: Path) -> None:
    probe, _ = run_probe(tmp_path, host_table())
    prof = resolve_profile(probe, env=ENV_EMPTY)
    assert probe.cpu_brand == "Apple M4 Pro" and probe.perf_cores == 8 and probe.physical_cores == 12
    assert probe.ram_gb == pytest.approx(24.0)
    assert prof.tier == "pro_m4"
    assert prof.ingest_workers == 2
    assert prof.hwaccel == "videotoolbox"
    assert prof.extract_vcodec == "hevc_videotoolbox"
    assert prof.source["ingest_workers"] == "yaml:machines"  # the machines pin, not the formula


def test_16gb_laptop_is_eco_single_worker(tmp_path: Path) -> None:
    probe, _ = run_probe(tmp_path, host_table(brand="Apple M2", perf=4, physical=8, mem_gib=16))
    prof = resolve_profile(probe, env=ENV_EMPTY)
    assert prof.tier == "eco"
    assert prof.ingest_workers == 1
    assert prof.gpu_overlap is False
    assert prof.vlm_batch_size == 1


def test_8gb_laptop_is_eco_and_valid(tmp_path: Path) -> None:
    probe, _ = run_probe(tmp_path, host_table(brand="Apple M1", perf=4, physical=8, mem_gib=8))
    prof = resolve_profile(probe, env=ENV_EMPTY)
    assert prof.tier == "eco" and prof.ingest_workers == 1
    assert prof.ingest_workers >= 1 and prof.prefetch_depth >= 0 and prof.max_prefetch_gb >= 0.0
    assert prof.score_threads >= 1 and prof.download_streams >= 1 and prof.fanout_max_outputs >= 1
    assert prof.ffmpeg_threads >= 2  # auto resolves to at least 2 threads


def test_air_24gb_four_perf_cores_is_balanced(tmp_path: Path) -> None:
    probe, _ = run_probe(tmp_path, host_table(brand="Apple M3", perf=4, physical=8, mem_gib=24))
    prof = resolve_profile(probe, env=ENV_EMPTY)
    assert prof.tier == "balanced"
    assert prof.ingest_workers == 1


def test_m4_max_64gb_is_workstation_four_workers(tmp_path: Path) -> None:
    probe, _ = run_probe(tmp_path, host_table(brand="Apple M4 Max", perf=12, physical=16, mem_gib=64,
                                              hwaccels=("videotoolbox",)))
    assert probe.apple_variant == "max" and probe.encode_engines == 2
    prof = resolve_profile(probe, env=ENV_EMPTY)
    assert prof.tier == "workstation_max"
    assert prof.ingest_workers == 4


def test_ultra_128gb_gets_six_workers(tmp_path: Path) -> None:
    probe, _ = run_probe(tmp_path, host_table(brand="Apple M2 Ultra", perf=20, physical=24, mem_gib=128))
    assert probe.apple_variant == "ultra" and probe.encode_engines == 4
    prof = resolve_profile(probe, env=ENV_EMPTY)
    assert prof.tier == "workstation_max"
    assert prof.ingest_workers == 6  # capped by ingest_workers_max


def test_m4_max_36gb_stays_pro_tier(tmp_path: Path) -> None:
    probe, _ = run_probe(tmp_path, host_table(brand="Apple M4 Max", perf=10, physical=14, mem_gib=36))
    prof = resolve_profile(probe, env=ENV_EMPTY)
    assert prof.tier == "pro_m4"
    assert prof.ingest_workers == 3


# ------------------------------------------------------------------------------------------------
# 8-12: Linux / Windows branches and encoder smoke ladder
# ------------------------------------------------------------------------------------------------
def _linux_cpuinfo(cores: int, brand: str = "AMD Ryzen 9 7950X 16-Core Processor") -> str:
    blocks = []
    for c in range(cores):
        blocks.append(f"processor\t: {c}\nmodel name\t: {brand}\nphysical id\t: 0\ncore id\t\t: {c}\n")
    return "\n".join(blocks)


def _patch_linux_host(monkeypatch: pytest.MonkeyPatch, mem_gib: float) -> None:
    total = int(mem_gib * GiB)
    page = 4096
    monkeypatch.setattr(hp.os, "sysconf", lambda name: {"SC_PAGE_SIZE": page, "SC_PHYS_PAGES": total // page}[name])


def test_linux_nvenc_workstation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_linux_host(monkeypatch, 62.7)
    table = host_table(system="Linux", encoders=("hevc_nvenc", "h264_nvenc", "libx264"), hwaccels=("cuda",),
                       nvidia="NVIDIA GeForce RTX 4090, 24564\n")
    table.pop("sysctl -n machdep.cpu.brand_string", None)
    reader = lambda p: _linux_cpuinfo(16) if p == "/proc/cpuinfo" else None  # noqa: E731
    probe, _ = run_probe(tmp_path, table, system="Linux", reader=reader)
    assert probe.gpu_vendor == "nvidia" and probe.gpu_vram_gb == pytest.approx(24.0, abs=0.1)
    prof = resolve_profile(probe, env=ENV_EMPTY)
    assert prof.tier == "workstation_max"
    assert prof.hwaccel == "cuda"
    assert prof.extract_vcodec == "hevc_nvenc"
    assert prof.gpu_backend == "none"


def test_nvenc_listed_but_smoke_fails_is_excluded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_linux_host(monkeypatch, 62.7)
    # NVENC shows up in `ffmpeg -encoders` on any build, but its smoke encode fails here: it must not be trusted.
    table = host_table(system="Linux", encoders=("libx264",), hwaccels=(), nvidia="NVIDIA GeForce RTX 4090, 24564\n")
    table.pop("sysctl -n machdep.cpu.brand_string", None)
    reader = lambda p: _linux_cpuinfo(16) if p == "/proc/cpuinfo" else None  # noqa: E731
    probe, _ = run_probe(tmp_path, table, system="Linux", reader=reader)
    assert "hevc_nvenc" not in probe.encoders_ok and "libx264" in probe.encoders_ok
    prof = resolve_profile(probe, env=ENV_EMPTY)
    assert prof.extract_vcodec == "libx264"
    assert prof.tier == "eco"


def test_linux_vaapi_laptop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_linux_host(monkeypatch, 15.5)
    table = host_table(system="Linux", encoders=("hevc_vaapi", "libx264"), hwaccels=("vaapi",))
    table.pop("sysctl -n machdep.cpu.brand_string", None)
    reader = lambda p: _linux_cpuinfo(8, "Intel Core i7-1165G7") if p == "/proc/cpuinfo" else None  # noqa: E731
    probe, runner = run_probe(tmp_path, table, system="Linux", reader=reader)
    assert "vaapi" in probe.hwaccels
    vaapi_smokes = [c for c in runner.calls if "hevc_vaapi" in c]
    assert vaapi_smokes and "-vaapi_device" in vaapi_smokes[0]
    prof = resolve_profile(probe, env=ENV_EMPTY)
    assert prof.tier == "eco"
    assert prof.hwaccel == "vaapi"


def test_cpu_only_box_is_eco_with_libx264(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_linux_host(monkeypatch, 32)
    table = host_table(system="Linux", encoders=("libx264",), hwaccels=())
    table.pop("sysctl -n machdep.cpu.brand_string", None)
    reader = lambda p: _linux_cpuinfo(16) if p == "/proc/cpuinfo" else None  # noqa: E731
    probe, _ = run_probe(tmp_path, table, system="Linux", reader=reader)
    prof = resolve_profile(probe, env=ENV_EMPTY)
    assert prof.tier == "eco"
    assert prof.hwaccel is None
    assert prof.extract_vcodec == "libx264"


def test_windows_branch_parses_ram_and_cores(tmp_path: Path) -> None:
    table = {
        "-hide_banner -version": (0, "ffmpeg version 8.1\n", ""),
        "-hide_banner -filters": (0, FILTERS_ALL, ""),
        "testsrc2=s=640x360": (0, "", ""),
        "-c:v libx264 -f null": (0, "", ""),
        "wmic cpu get name": (0, "Name=Intel(R) Core(TM) i7-12700H\n", ""),
        "wmic cpu get NumberOfCores": (0, "NumberOfCores=14\n", ""),
        "wmic computersystem get TotalPhysicalMemory": (0, f"TotalPhysicalMemory={32 * GiB}\n", ""),
    }
    probe, _ = run_probe(tmp_path, table, system="Windows")
    assert probe.os == "Windows"
    assert probe.cpu_brand.startswith("Intel")
    assert probe.physical_cores == 14 and probe.perf_cores == 14
    assert probe.ram_gb == pytest.approx(32.0, abs=0.01)
    assert not any("ram_gb" in e for e in probe.probe_errors)


# ------------------------------------------------------------------------------------------------
# 13-14: hard failure only for missing filters; probe never raises
# ------------------------------------------------------------------------------------------------
def test_missing_v360_filter_raises(tmp_path: Path) -> None:
    no_v360 = FILTERS_ALL.replace(" ... v360            Convert 360 projection\n", "")
    probe, _ = run_probe(tmp_path, host_table(filters=no_v360))
    assert "v360" in probe.filters_missing
    with pytest.raises(HardwareProfileError, match="v360"):
        resolve_profile(probe, env=ENV_EMPTY)


def test_probe_never_raises_when_tools_missing(tmp_path: Path) -> None:
    class Broken:
        calls = 0

        def __call__(self, cmd, timeout_s: float = 5.0):
            Broken.calls += 1
            raise OSError("no such binary")  # a misbehaving runner must still not escape the probe

    probe = probe_hardware(run=Broken(), system="Darwin", paths={"scratch": tmp_path}, ffmpeg="/fake/ffmpeg",
                           use_cache=False, cache_path=tmp_path / "c.json")
    assert probe.probe_errors, "failures must be recorded"
    prof = resolve_profile(probe, env=ENV_EMPTY)
    assert prof.tier == "eco"
    assert prof.extract_vcodec == "libx264" and prof.hwaccel is None


# ------------------------------------------------------------------------------------------------
# 15-16: Apple brand parsing, engine table, battery demotion
# ------------------------------------------------------------------------------------------------
def test_apple_brand_parsing() -> None:
    assert _apple_parse("Apple M1") == ("M1", "base")
    assert _apple_parse("Apple M2 Pro") == ("M2", "pro")
    assert _apple_parse("Apple M3 Max") == ("M3", "max")
    assert _apple_parse("Apple M1 Ultra") == ("M1", "ultra")
    assert _apple_parse("Apple M9") == ("M9", "base")  # unknown generation: parsed, engines fall back to the base table
    assert _apple_parse("Intel(R) Core(TM) i7") == (None, None)
    assert _engines("base", "apple", 16) == (1, 1)
    assert _engines("pro", "apple", 24) == (1, 1)
    assert _engines("max", "apple", 64) == (2, 1)
    assert _engines("ultra", "apple", 128) == (4, 2)
    assert _engines("base", "apple", 16) == _engines("base", "apple", 16)
    assert _engines(None, "nvidia", 24.0) == (2, 1)
    assert _engines(None, "nvidia", 8.0) == (1, 1)
    assert _engines(None, "none", 0.0) == (1, 1)


def test_battery_demotes_one_tier_and_can_be_ignored() -> None:
    assert select_tier(make_probe(on_battery=False), ignore_battery=False) == "pro_m4"
    assert select_tier(make_probe(on_battery=True), ignore_battery=False) == "balanced"
    assert select_tier(make_probe(on_battery=True), ignore_battery=True) == "pro_m4"
    assert select_tier(make_probe(on_battery=True, ram_gb=16.0, perf_cores=4, apple_variant="base"), ignore_battery=False) == "eco"
    # Through the env toggle as well (use an unpinned brand: the shipped "Apple M4 Pro*" pin forces its tier, see below)
    unpinned = dict(cpu_brand="Apple M4 Max")
    prof = resolve_profile(make_probe(on_battery=True, **unpinned), env={"VIDX_HW_IGNORE_BATTERY": "1"})
    assert prof.tier == "pro_m4"
    assert resolve_profile(make_probe(on_battery=True, **unpinned), env={}).tier == "balanced"
    # A machines pin is a deliberate user choice and sits above automatic selection, battery included
    assert resolve_profile(make_probe(on_battery=True), env={}).tier == "pro_m4"


# ------------------------------------------------------------------------------------------------
# 17-18: override precedence and forcing a tier
# ------------------------------------------------------------------------------------------------
def test_precedence_builtin_yaml_machine_overrides_env_cli(tmp_path: Path) -> None:
    yaml_all = write_yaml(tmp_path, "all.yaml", """
schema: vidx.hardware_profiles/v1
machines:
  - match: {cpu_brand: "Apple M4 Pro*"}
    set: {max_prefetch_gb: 18}
overrides: {max_prefetch_gb: 20}
""")
    probe = make_probe()
    env_all = {"VIDX_HW_MAX_PREFETCH_GB": "30"}
    cli_all = {"max_prefetch_gb": 40.0}

    prof = resolve_profile(probe, yaml_path=yaml_all, env=env_all, cli=cli_all)
    assert (prof.max_prefetch_gb, prof.source["max_prefetch_gb"]) == (40.0, "cli")

    prof = resolve_profile(probe, yaml_path=yaml_all, env=env_all, cli=None)
    assert (prof.max_prefetch_gb, prof.source["max_prefetch_gb"]) == (30.0, "env")

    prof = resolve_profile(probe, yaml_path=yaml_all, env={}, cli=None)
    assert (prof.max_prefetch_gb, prof.source["max_prefetch_gb"]) == (20.0, "yaml:overrides")

    yaml_no_overrides = write_yaml(tmp_path, "machine_only.yaml", """
schema: vidx.hardware_profiles/v1
machines:
  - match: {cpu_brand: "Apple M4 Pro*"}
    set: {max_prefetch_gb: 18}
""")
    prof = resolve_profile(probe, yaml_path=yaml_no_overrides, env={}, cli=None)
    assert (prof.max_prefetch_gb, prof.source["max_prefetch_gb"]) == (18.0, "yaml:machines")

    prof = resolve_profile(probe, yaml_path=tmp_path / "missing.yaml", env={}, cli=None)
    assert (prof.max_prefetch_gb, prof.source["max_prefetch_gb"]) == (16.0, "yaml:tiers")  # pro_m4 tier value

    prof = resolve_profile(probe, yaml_path=tmp_path / "missing.yaml", env={}, cli=None)
    assert prof.source["max_prefetch_gb"] != "builtin"  # every tier-level knob is attributed to the tier layer


def test_env_and_cli_can_force_tier(tmp_path: Path) -> None:
    probe = make_probe()  # would be pro_m4
    assert resolve_profile(probe, env={}).tier == "pro_m4"
    eco = resolve_profile(probe, env={"VIDX_HW_TIER": "eco"})
    assert eco.tier == "eco"
    assert eco.prefetch_depth == 1 and eco.max_prefetch_gb == pytest.approx(6.0)
    assert eco.source["tier"] == "env"
    beaten = resolve_profile(probe, env={"VIDX_HW_TIER": "eco"}, cli={"tier": "workstation_max"})
    assert beaten.tier == "workstation_max"
    assert beaten.source["tier"] == "cli"
    via_alias = resolve_profile(probe, env={"MOMENTIQ_PROFILE": "balanced"})
    assert via_alias.tier == "balanced"


# ------------------------------------------------------------------------------------------------
# 19-20: validation and the built-in table
# ------------------------------------------------------------------------------------------------
def test_invalid_values_rejected(tmp_path: Path) -> None:
    probe = make_probe()
    with pytest.raises(HardwareProfileError, match="ingest_workers"):
        resolve_profile(probe, env={}, cli={"ingest_workers": 0})
    bad_knob = write_yaml(tmp_path, "knob.yaml", "overrides: {not_a_knob: 3}\n")
    with pytest.raises(HardwareProfileError, match="not_a_knob"):
        resolve_profile(probe, yaml_path=bad_knob, env={})
    bad_tier = write_yaml(tmp_path, "tier.yaml", "tiers:\n  mega: {}\n")
    with pytest.raises(HardwareProfileError, match="mega"):
        load_profiles_yaml(bad_tier)
    bad_schema = write_yaml(tmp_path, "schema.yaml", "schema: vidx.hardware_profiles/v0\n")
    with pytest.raises(HardwareProfileError, match="schema"):
        load_profiles_yaml(bad_schema)
    with pytest.raises(HardwareProfileError, match="VIDX_HW_INGEST_WORKERS|ingest_workers"):
        resolve_profile(probe, env={"VIDX_HW_INGEST_WORKERS": "-1"})
    with pytest.raises(HardwareProfileError, match="max_prefetch_gb"):
        resolve_profile(probe, env={"VIDX_HW_MAX_PREFETCH_GB": "lots"})


def test_missing_yaml_equals_shipped_yaml() -> None:
    shipped = hp.DEFAULT_YAML
    assert shipped.exists(), "configs/hardware_profiles.yaml must ship with the repo"
    probes = [
        make_probe(),
        make_probe(cpu_brand="Apple M2", apple_chip="M2", apple_variant="base", perf_cores=4, ram_gb=16.0, logical_cores=8,
                   physical_cores=8, gpu_vram_gb=16.0),
        make_probe(os="Linux", apple_chip=None, apple_variant=None, gpu_vendor="nvidia", gpu_vram_gb=24.0, ram_gb=62.7,
                   perf_cores=16, encode_engines=2, hwaccels=("cuda",), encoders_ok=("hevc_nvenc", "libx264"),
                   cpu_brand="AMD Ryzen", on_battery=None),
    ]
    for probe in probes:
        with_file = resolve_profile(probe, yaml_path=shipped, env={})
        without_file = resolve_profile(probe, yaml_path=Path("/definitely/not/here.yaml"), env={})
        assert with_file == without_file
        assert with_file.to_json() == without_file.to_json()


# ------------------------------------------------------------------------------------------------
# 21-24: runtime clamps and determinism
# ------------------------------------------------------------------------------------------------
def test_runtime_clamp_disk_matches_this_mac() -> None:
    prof = resolve_profile(make_probe(), env={})
    assert prof.ingest_workers == 2 and prof.prefetch_depth == 2 and prof.max_prefetch_gb == pytest.approx(16.0)
    clamped = clamp_to_runtime(prof, free_scratch_gb=24.0, largest_master_gb=5.3, ram_gb=24.0, clamp=True)
    assert clamped.max_prefetch_gb == pytest.approx(11.0)  # 24 free - 10 floor - 3 output reserve
    assert clamped.ingest_workers == 2
    assert clamped.prefetch_depth == 0  # 2 x 5.3 GB already fills the 11 GB, so no look-ahead
    assert clamped.source["prefetch_depth"] == "clamp:disk"
    assert clamped.source["max_prefetch_gb"] == "clamp:disk"


def test_runtime_clamp_ram_reduces_workers() -> None:
    prof = resolve_profile(make_probe(), env={}, cli={"ingest_workers": 6})
    assert prof.ingest_workers == 6
    clamped = clamp_to_runtime(prof, free_scratch_gb=100.0, largest_master_gb=0.0, ram_gb=24.0, clamp=True)
    # 24 GiB - 6 OS - 6 GPU reserve (gpu_overlap) = 12 GiB; 4 GiB per worker -> 3 workers
    assert clamped.ingest_workers == 3
    assert clamped.source["ingest_workers"] == "clamp:ram"


def test_no_clamp_leaves_values_untouched() -> None:
    prof = resolve_profile(make_probe(), env={}, cli={"ingest_workers": 6})
    assert clamp_to_runtime(prof, free_scratch_gb=5.0, largest_master_gb=5.3, ram_gb=8.0, clamp=False) is prof
    safety_off = dataclasses.replace(prof, safety={**dict(prof.safety), "clamp": False})
    assert safety_off.safety["clamp"] is False
    assert clamp_to_runtime(safety_off, free_scratch_gb=5.0, largest_master_gb=5.3, ram_gb=8.0, clamp=True) is safety_off


def test_profile_is_deterministic() -> None:
    a = resolve_profile(make_probe(), env={})
    b = resolve_profile(make_probe(), env={})
    assert a == b
    assert a.to_json() == b.to_json()
    assert json.loads(a.to_json())["tier"] == "pro_m4"
    assert list(json.loads(a.to_json()).keys()) == sorted(json.loads(a.to_json()).keys())


# ------------------------------------------------------------------------------------------------
# 25-26: probe cache, vcodec args
# ------------------------------------------------------------------------------------------------
def test_probe_cache_roundtrip_and_invalidation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VIDX_HW_REPROBE", raising=False)
    ffmpeg = tmp_path / "ffmpeg"
    ffmpeg.write_text("#!/bin/sh\n")
    os.utime(ffmpeg, (1_700_000_000, 1_700_000_000))
    cache = tmp_path / "cache.json"
    table = host_table()

    def probe_once(ff: str) -> tuple[HardwareProbe, FakeRunner]:
        runner = FakeRunner(table)
        p = probe_hardware(run=runner, system="Darwin", paths={"scratch": tmp_path}, ffmpeg=ff,
                           use_cache=True, cache_path=cache)
        return p, runner

    first, r1 = probe_once(str(ffmpeg))
    assert r1.smoke_calls(), "first probe must smoke-test encoders"
    assert cache.exists()
    assert "free_gb" not in cache.read_text(encoding="utf-8"), "free space is never cached"

    second, r2 = probe_once(str(ffmpeg))
    assert r2.smoke_calls() == [], "cache hit must skip the smoke encodes"
    assert second.encoders_ok == first.encoders_ok and second.hwaccels == first.hwaccels
    assert second.free_gb and all(v >= 0 for v in second.free_gb.values())  # re-read every time

    os.utime(ffmpeg, (1_800_000_000, 1_800_000_000))  # the ffmpeg binary changed: cache key no longer matches
    _, r3 = probe_once(str(ffmpeg))
    assert r3.smoke_calls(), "changed ffmpeg mtime must force a re-probe"


def test_vcodec_args_substitute_bitrate() -> None:
    prof = resolve_profile(make_probe(), env={})
    args = prof.vcodec_args("hevc_videotoolbox", 6000)
    assert args[:2] == ["-c:v", "hevc_videotoolbox"]
    assert args[args.index("-b:v") + 1] == "6000k"
    assert args[args.index("-tag:v") + 1] == "hvc1"
    assert prof.hw_args() == ["-hwaccel", "videotoolbox"]
    assert resolve_profile(make_probe(hwaccels=()), env={}).hw_args() == []


# ------------------------------------------------------------------------------------------------
# Extras: the CLI prints the detected profile as JSON; the human summary names every knob's source
# ------------------------------------------------------------------------------------------------
def test_cli_prints_probe_and_profile_json(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    fake = make_probe()
    monkeypatch.setattr(hp, "probe_hardware", lambda **kw: fake)
    monkeypatch.setenv("VIDX_HW_NO_CLAMP", "1")
    rc = hp.main(["--no-smoke"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert set(out) == {"probe", "profile"}
    assert out["profile"]["tier"] == "pro_m4"
    assert out["profile"]["ingest_workers"] == 2
    assert out["probe"]["cpu_brand"] == "Apple M4 Pro"


def test_describe_lists_every_knob_with_its_source() -> None:
    probe = make_probe()
    text = describe(resolve_profile(probe, env={}), probe)
    assert "tier    : pro_m4" in text
    assert "ingest_workers" in text and "[yaml:machines]" in text
    assert TIERS == ("eco", "balanced", "pro_m4", "workstation_max")
