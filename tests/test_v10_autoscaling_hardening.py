"""v1.0 hardening: -nostdin on every reframe FFmpeg call, volume-aware DiskGuard, single-decode split=4 builder,
per-stage timers, ingest pool + codec fallback, chunk-safe render naming and atomic VFX cache writes.

Pure command-string and fake-runner tests only: no real ffmpeg, no network, nothing outside tmp_path.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import cv2

from vidx.core import hardware_profile as hp
from vidx.core.hardware_profile import HardwareProbe, resolve_profile
from vidx.core.schemas import CaptionCue, EditPlan, ReframeRecipe, TimelineClip
from vidx.m01_reframe import reframe as rf
from vidx.m01_reframe.reframe import ProjectionType
from vidx.m03_intel import rolling_batch_crawler as rbc
from vidx.m03_intel import shot_window_index as swi
from vidx.m03_intel.shot_window_index import DATA_VOLUME, GB, DiskFloorError, DiskGuard
from vidx.m06_render import render as render_mod
from vidx.m06_render import vfx as vfx_mod

DUAL = ProjectionType.DFISHEYE_DUAL_STREAM
SRC_DURATION = 40.0


# ------------------------------------------------------------------------------------------------
# 1. -nostdin on every FFmpeg call in reframe.py (all five call sites)
# ------------------------------------------------------------------------------------------------
class _Done:
    returncode = 0
    stdout = ""
    stderr = ""


def test_every_reframe_ffmpeg_call_has_nostdin_and_devnull(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def fake_run(cmd, *args, **kw):  # noqa: ANN001
        calls.append((list(cmd), kw))
        return _Done()

    monkeypatch.setattr(rf.subprocess, "run", fake_run)
    src = tmp_path / "clip.insv"
    src.write_bytes(b"x")
    rf.probe_compass_window(src, DUAL, 1.0, [{"yaw": 0.0}], 193.0, 193.0)                 # call site 1
    rf.estimate_horizon_roll_series(src, 10.0, projection=DUAL)                          # call site 2
    rf.extract_4dir_index_frames_and_flac(src, tmp_path / "fr", tmp_path / "a.flac",     # call site 3
                                          duration_sec=2.0, projection=DUAL)
    rf._extract_flat_clip(src, tmp_path / "o.mp4", DUAL, 0.0, 2.0,                       # call site 4
                          ReframeRecipe(mode="locked_angle", horizon_lock=False), 640, 360, True)
    rf._grab_flat_gray(src, DUAL, 1.0, 0.0, 193.0, 193.0)                                # call site 5

    ffmpeg_calls = [(c, kw) for c, kw in calls if c and c[0] == "ffmpeg"]
    assert len(ffmpeg_calls) >= 5, "each reframe entry point should have launched ffmpeg"
    for cmd, kw in ffmpeg_calls:
        assert "-nostdin" in cmd, f"missing -nostdin: {' '.join(cmd[:6])}"
        assert cmd.index("-nostdin") < cmd.index("-i")
        assert kw.get("stdin") is subprocess.DEVNULL


# ------------------------------------------------------------------------------------------------
# 2. Volume-aware DiskGuard
# ------------------------------------------------------------------------------------------------
class _Usage:
    def __init__(self, free_gb: float = 40.0) -> None:
        self.free_gb = free_gb
        self.seen: list[str] = []

    def __call__(self, path: str):  # noqa: ANN204
        self.seen.append(path)
        return shutil._ntuple_diskusage(int(500 * GB), int((500 - self.free_gb) * GB), int(self.free_gb * GB))


def test_diskguard_measures_the_scratch_volume_not_the_data_volume(tmp_path: Path) -> None:
    usage = _Usage()
    scratch = tmp_path / "ext_ssd" / "vidx_scratch"  # does not exist yet: the mount point stands in for the volume
    guard = DiskGuard(10.0, scratch, usage_fn=usage, protected_roots=[])
    guard.free_gb()
    assert usage.seen[-1] == str(tmp_path)  # nearest existing ancestor
    scratch.mkdir(parents=True)
    guard.free_gb()
    assert usage.seen[-1] == str(scratch)
    assert DATA_VOLUME not in usage.seen


def test_diskguard_explicit_volume_path_wins_over_scratch(tmp_path: Path) -> None:
    usage = _Usage()
    guard = DiskGuard(10.0, tmp_path / "scratch", usage_fn=usage, protected_roots=[], volume_path=tmp_path / "other_vol")
    guard.free_gb()
    assert usage.seen[-1] == str(tmp_path / "other_vol")


def test_diskguard_without_scratch_keeps_legacy_data_volume(tmp_path: Path) -> None:
    usage = _Usage()
    guard = DiskGuard(10.0, None, usage_fn=usage, protected_roots=[])
    guard.free_gb()
    assert usage.seen[-1] == DATA_VOLUME


# ------------------------------------------------------------------------------------------------
# 3. Single-decode split=4 builder (command strings only)
# ------------------------------------------------------------------------------------------------
def _fanout_cmd(tmp_path: Path, **kw: Any) -> list[str]:
    outs = [tmp_path / f"o{k}.mp4" for k in range(4)]
    kw.setdefault("roll_cmd_path", tmp_path / "fan.cmd")
    return rbc.build_fanout4_extract_cmd(tmp_path / "src.insv", outs, t0=10.0, dur=30.0, **kw)


def test_fanout4_is_one_decode_one_hstack_four_views(tmp_path: Path) -> None:
    cmd = _fanout_cmd(tmp_path)
    assert cmd.count("-i") == 1
    chain = cmd[cmd.index("-filter_complex") + 1]
    assert chain.count("hstack") == 1 and "split=4" in chain
    for k in range(4):
        assert f"v360@lvl{k}=" in chain and f"[o{k}]" in chain
    assert "yaw=-90.0" in chain  # camera-relative 270 is normalised to -90 for v360
    assert chain.index("sendcmd") < chain.index("split=4")  # roll is applied before the split, once
    assert cmd.count("-map") == 8  # video + audio map per output
    assert [c for c in cmd if c.endswith(".mp4")] == [str(tmp_path / f"o{k}.mp4") for k in range(4)]


def test_fanout4_has_nostdin_and_seeks_before_input(tmp_path: Path) -> None:
    cmd = _fanout_cmd(tmp_path)
    assert "-nostdin" in cmd and cmd.index("-nostdin") < cmd.index("-i")
    assert cmd.index("-ss") < cmd.index("-i")
    assert cmd[cmd.index("-ss") + 1] == "10.000" and cmd[cmd.index("-t") + 1] == "30.000"


def test_fanout4_roll_is_optional_and_rorder_is_opt_in(tmp_path: Path) -> None:
    no_roll = _fanout_cmd(tmp_path, roll_cmd_path=None)
    chain = no_roll[no_roll.index("-filter_complex") + 1]
    assert "sendcmd" not in chain and "v360@lvl" not in chain
    assert "v360=input=" in chain
    assert "rorder" not in chain  # geometry unchanged by default (decision D4 still open)
    with_rorder = _fanout_cmd(tmp_path, rorder="rpy")
    assert "rorder=rpy" in with_rorder[with_rorder.index("-filter_complex") + 1]


def test_fanout4_without_audio_has_no_audio_maps(tmp_path: Path) -> None:
    cmd = _fanout_cmd(tmp_path, has_audio=False)
    assert "0:a:0" not in cmd and "-c:a" not in cmd and "asplit" not in cmd[cmd.index("-filter_complex") + 1]


def test_fanout4_rejects_mismatched_outputs(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        rbc.build_fanout4_extract_cmd(tmp_path / "s.insv", [tmp_path / "a.mp4"], t0=0.0, dur=1.0)


def test_v360_default_string_is_unchanged() -> None:
    got = rbc._v360_flat("", yaw=90, w=1920, h=1080, h_fov=82.0)
    assert got == (f"v360=input=dfisheye:ih_fov={rbc.LENS_FOV}:iv_fov={rbc.LENS_FOV}:output=flat:"
                   "h_fov=82.0:yaw=90.0:w=1920:h=1080:interp=lanczos")


# ------------------------------------------------------------------------------------------------
# 4-7. Crawler: timers, pool, fallback, floor breach (fake ffmpeg, real SQLite + ledger)
# ------------------------------------------------------------------------------------------------
class FakeUsage:
    def __init__(self, free_gb: float) -> None:
        self.free_gb = free_gb

    def __call__(self, path: str):  # noqa: ANN204
        return shutil._ntuple_diskusage(int(500 * GB), int((500 - self.free_gb) * GB), int(self.free_gb * GB))


class FakeFfmpeg:
    """Writes the JPEG / FLAC / MP4 stubs the crawler expects. Thread-safe enough for the pool tests."""

    def __init__(self, *, fail_codec: str | None = None, breach_on_call: int | None = None, guard: DiskGuard | None = None):
        self.cmds: list[list[str]] = []
        self.durations: dict[str, float] = {}
        self.fail_codec = fail_codec
        self.breach_on_call = breach_on_call
        self.guard = guard
        self._lock = threading.Lock()

    def __call__(self, cmd):  # noqa: ANN001
        cmd = list(cmd)
        with self._lock:
            self.cmds.append(cmd)
            n = len(self.cmds)
        if self.breach_on_call is not None and n == self.breach_on_call and self.guard is not None:
            self.guard.breached.set()
            raise DiskFloorError("simulated floor breach")
        if self.fail_codec and self.fail_codec in cmd and "-c:v" in cmd and cmd[cmd.index("-c:v") + 1] == self.fail_codec:
            raise rbc.CrawlerError(f"simulated {self.fail_codec} failure")
        rng = np.random.default_rng(1)
        for pat in [c for c in cmd if c.endswith(".jpg")]:
            for i in range(3):
                p = Path(pat.replace("%04d", f"{i:04d}"))
                p.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(p), rng.integers(0, 255, (90, 160, 3), dtype=np.uint8))
        if any(c.endswith(".flac") for c in cmd):
            Path(next(c for c in cmd if c.endswith(".flac"))).write_bytes(b"fLaC-stub")
        mp4 = [c for c in cmd if c.endswith(".mp4")]
        for out in mp4:
            Path(out).write_bytes(b"mp4-stub")
            with self._lock:
                self.durations[out] = float(cmd[cmd.index("-t") + 1])

    def probe(self, path):  # noqa: ANN001, ANN201
        p = str(path)
        if p in self.durations:
            return {"duration": self.durations[p], "height": 1080, "width": 1920, "fps": 30.0, "n_video": 1, "has_audio": True}
        return {"duration": SRC_DURATION, "height": 2880, "width": 2880, "fps": 29.97, "n_video": 2, "has_audio": True}


def _master(dir_: Path, idx: int) -> Path:
    dir_.mkdir(parents=True, exist_ok=True)
    p = dir_ / f"VID_20251225_2008{40 + idx:02d}_00_{190 + idx}.insv"
    p.write_bytes(os.urandom(4096) + bytes([idx]))
    return p


def _crawler(tmp_path: Path, ff: FakeFfmpeg, *, workers: int = 1, free_gb: float = 80.0,
             profile: Any = None) -> tuple[rbc.RollingBatchCrawler, Path, DiskGuard]:
    scratch = tmp_path / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    guard = DiskGuard(10.0, scratch, usage_fn=FakeUsage(free_gb), probe_fn=lambda p: Path(p).exists(),
                      protected_roots=[tmp_path / "Desktop" / "DCIM"])
    cfg = rbc.CrawlerConfig(project_dir=tmp_path / "proj", scratch_root=scratch, ingest_workers=workers, profile=profile)
    crawler = rbc.RollingBatchCrawler(
        cfg, guard=guard, runner=ff, face_fn=lambda img: 2,
        audio_fn=lambda f, a, b: {"prebaked_music_tonality_score": 0.7, "speech_band_snr_db": 15.0, "wind_rumble_ratio": 0.1,
                                  "rms_db": -20.0, "laughter_or_exclamation_peaks": [{"t_sec": 2.5}],
                                  "clean_breath_cut_points_sec": [4.5]},
        probe_fn=ff.probe, roll_fn=lambda *a: None,
    )
    return crawler, scratch, guard


def _scratch_clips(scratch: Path, n: int) -> list[rbc.ClipSource]:
    clips = []
    for i in range(n):
        p = _master(scratch, i)
        clips.append(rbc.make_source(p, where="drive_scratch", expected_md5=swi.md5_file(p)))
    return clips


def _verified_rows(crawler: rbc.RollingBatchCrawler) -> list[dict[str, Any]]:
    return [r for r in crawler.ledger.rows() if r.get("event") == "clip_verified"]


def test_clip_verified_row_carries_stage_timers(tmp_path: Path) -> None:
    ff = FakeFfmpeg()
    crawler, scratch, _ = _crawler(tmp_path, ff)
    results = crawler.run_remote_drive_batch(_scratch_clips(scratch, 1))
    assert results[0].status == "verified"
    rows = _verified_rows(crawler)
    assert len(rows) == 1
    row = rows[0]
    for key in ("md5_sec", "index_sec", "score_sec", "extract_sec", "total_sec"):
        assert key in row and isinstance(row[key], float) and row[key] >= 0.0, key
    stages = row["md5_sec"] + row["index_sec"] + row["score_sec"] + row["extract_sec"]
    assert row["total_sec"] + 0.01 >= stages  # total covers every timed stage
    purged = [r for r in crawler.ledger.rows() if r.get("event") == "scratch_purged"]
    assert purged and isinstance(purged[0]["purge_sec"], float)


def test_old_ledger_rows_without_timers_still_read(tmp_path: Path) -> None:
    ledger = rbc.Ledger(tmp_path / "ledger.jsonl")
    ledger.append({"event": "clip_verified", "clip_key": "old", "md5": "x", "pipeline_version": "v0"})
    rows = [r for r in ledger.rows() if r.get("event") == "clip_verified"]
    assert rows and "total_sec" not in rows[0]


def test_ingest_pool_returns_input_order_and_writes_every_clip(tmp_path: Path) -> None:
    ff = FakeFfmpeg()
    crawler, scratch, _ = _crawler(tmp_path, ff, workers=3)
    clips = _scratch_clips(scratch, 6)
    results = crawler.run_remote_drive_batch(clips)
    assert crawler.effective_ingest_workers == 3
    assert [r.clip_key for r in results] == [c.clip_key for c in clips]
    assert all(r.status == "verified" and r.purged for r in results)
    assert len(_verified_rows(crawler)) == 6
    assert len(crawler.results) == 6  # appended under the results lock, no lost updates


def test_floor_breach_in_one_worker_stops_the_batch(tmp_path: Path) -> None:
    ff = FakeFfmpeg()
    crawler, scratch, guard = _crawler(tmp_path, ff, workers=3)
    ff.breach_on_call = 2
    ff.guard = guard
    with pytest.raises(DiskFloorError):
        crawler.run_remote_drive_batch(_scratch_clips(scratch, 6))
    assert len(_verified_rows(crawler)) < 6


def test_worker_count_is_capped_by_free_headroom(tmp_path: Path) -> None:
    ff = FakeFfmpeg()
    clips_dir = tmp_path / "clips"
    clips = []
    for i in range(4):
        p = _master(clips_dir, i)
        with p.open("r+b") as fh:  # sparse 1.2 GB files: no real disk used
            fh.truncate(int(1.2 * GB))
        clips.append(rbc.make_source(p, where="drive_scratch", expected_md5="0" * 32))
    crawler, _, _ = _crawler(tmp_path, ff, workers=3, free_gb=30.0)  # headroom 20 GB; 2 x 1.2 GB x 2 = 4.8 GB per worker
    assert crawler._effective_workers(clips) == 3
    crawler_tight, _, _ = _crawler(tmp_path / "tight", ff, workers=3, free_gb=14.0)  # headroom 4 GB: one clip at a time
    assert crawler_tight._effective_workers(clips) == 1
    crawler_one, _, _ = _crawler(tmp_path / "one", ff, workers=1, free_gb=80.0)
    assert crawler_one._effective_workers(clips) == 1


def _profile(**over: Any) -> Any:
    base = dict(os="Darwin", arch="arm64", cpu_brand="Apple M4 Pro", apple_chip="M4", apple_variant="pro",
                logical_cores=12, physical_cores=12, perf_cores=8, ram_gb=24.0, gpu_vendor="apple", gpu_name="M4 Pro",
                gpu_vram_gb=24.0, encode_engines=1, decode_engines=1, hwaccels=("videotoolbox",),
                encoders_ok=("hevc_videotoolbox", "h264_videotoolbox", "libx264"), filters_ok=True,
                ffmpeg_version="ffmpeg 8.1", on_battery=False, free_gb={"scratch": 24.0}, probe_errors=())
    base.update(over)
    return resolve_profile(HardwareProbe(**base), env={})


def test_profile_codec_fallback_still_verifies_the_clip(tmp_path: Path) -> None:
    ff = FakeFfmpeg(fail_codec="hevc_videotoolbox")
    crawler, scratch, _ = _crawler(tmp_path, ff, profile=_profile())
    results = crawler.run_remote_drive_batch(_scratch_clips(scratch, 1))
    assert results[0].status == "verified"
    extracts = [c for c in ff.cmds if "-c:v" in c and c[c.index("-c:v") + 1] != "libx264" and c[-1].endswith(".mp4")]
    codecs_tried = [c[c.index("-c:v") + 1] for c in extracts]
    assert codecs_tried[0] == "hevc_videotoolbox" and codecs_tried[1] == "h264_videotoolbox"


def test_without_profile_a_codec_failure_is_not_retried(tmp_path: Path) -> None:
    ff = FakeFfmpeg(fail_codec="hevc_videotoolbox")
    crawler, scratch, _ = _crawler(tmp_path, ff, profile=None)
    results = crawler.run_remote_drive_batch(_scratch_clips(scratch, 1))
    assert results[0].status == "failed"  # v0.9 behaviour: one attempt, the clip is recorded as failed
    assert not any(c[c.index("-c:v") + 1] == "h264_videotoolbox" for c in ff.cmds if "-c:v" in c)


def test_crawler_defaults_come_from_profile_only_when_given(tmp_path: Path) -> None:
    ff = FakeFfmpeg()
    bare, _, _ = _crawler(tmp_path / "a", ff)
    assert bare.hwaccel == "videotoolbox" and bare.vcodec == "hevc_videotoolbox" and bare.ingest_workers == 1
    prof_c, _, _ = _crawler(tmp_path / "b", ff, workers=1, profile=_profile(ram_gb=64.0, perf_cores=12))
    assert prof_c.ingest_workers == 1  # explicit ingest_workers=1 beats the profile
    auto, _, _ = _crawler(tmp_path / "c", ff, workers=1, profile=_profile())
    assert auto.hwaccel == "videotoolbox"


# ------------------------------------------------------------------------------------------------
# 8. Render: worker precedence, chunk-safe captions, parallel == sequential, clean failures
# ------------------------------------------------------------------------------------------------
def test_resolve_render_workers_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VIDX_RENDER_WORKERS", raising=False)
    prof = _profile()  # render_chunks 2 on pro_m4
    assert render_mod.resolve_render_workers() == 1  # v0.9 default
    assert render_mod.resolve_render_workers(profile=prof) == 2
    monkeypatch.setenv("VIDX_RENDER_WORKERS", "3")
    assert render_mod.resolve_render_workers(profile=prof) == 3
    assert render_mod.resolve_render_workers(render_workers=5, profile=prof) == 5  # argument beats env
    assert render_mod.resolve_render_workers(render_workers=0) == 1  # never below one worker
    monkeypatch.setenv("VIDX_RENDER_WORKERS", "many")
    with pytest.raises(ValueError, match="VIDX_RENDER_WORKERS"):
        render_mod.resolve_render_workers()


def _mk_clip(seg: str, **kw: Any) -> TimelineClip:
    base: dict[str, Any] = dict(segment_id=seg, shot_id=seg, stream_id=f"s_{seg}", sync_group_id="sg", view_role="front_pov",
                                source_path="x.mp4", in_sec=0.0, out_sec=1.0)
    base.update(kw)
    return TimelineClip(**base)


def _plan(n_clips: int, n_caps: int) -> EditPlan:
    clips = [_mk_clip(f"s{i}") for i in range(n_clips)]
    caps = [CaptionCue(cue_id=f"c{i}", text="hello", start_sec=i * 0.5, end_sec=i * 0.5 + 0.9) for i in range(n_caps)]
    return EditPlan(project="p", plan_id="pl", story_id="st", title="T", format_preset="youtube_vlog_16x9",
                    width=320, height=180, clips=clips, captions=caps)


def _patch_render(monkeypatch: pytest.MonkeyPatch, *, fail_chunk_first_seg: str | None = None) -> dict[str, Any]:
    rec: dict[str, Any] = {"slices": {}, "cap_dirs": [], "lock": threading.Lock()}

    def fake_slice(clips_slice: list, cues_slice: list, **kw: Any) -> list[str]:
        first = clips_slice[0].segment_id
        if fail_chunk_first_seg and first == fail_chunk_first_seg:
            raise RuntimeError("boom")
        time.sleep(0.01)
        kw["filter_path"].write_text(f"# chunk starts {first} with {len(clips_slice)} clips\n")
        kw["cap_dir"].mkdir(parents=True, exist_ok=True)
        with rec["lock"]:
            rec["slices"][first] = [c.segment_id for c in clips_slice]
            rec["cap_dirs"].append(kw["cap_dir"])
        return ["ffmpeg"]

    monkeypatch.setattr(render_mod, "_render_video_slice", fake_slice)
    monkeypatch.setattr(render_mod, "subprocess", SimpleNamespace(run=lambda *a, **k: SimpleNamespace(returncode=0, stderr="", stdout="")))
    monkeypatch.setattr(render_mod, "probe_media", lambda p: {"format": {"duration": "1.0"}})
    monkeypatch.setattr(render_mod, "log_cost", lambda *a, **k: None)
    monkeypatch.setattr(render_mod, "_preprobe_grade_context", lambda clips: ([None] * len(clips), [None] * len(clips)))
    return rec


def test_parallel_chunks_match_sequential_and_get_distinct_caption_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan = _plan(50, 45)  # caption-heavy: chunks of <= 12 clips
    rec_seq = _patch_render(monkeypatch)
    render_mod.run_render_pipeline(plan, tmp_path / "seq", render_workers=1)
    seq_filter = (tmp_path / "seq" / "06_render" / "pl_filter_graph.txt").read_text(encoding="utf-8")
    rec_par = _patch_render(monkeypatch)
    render_mod.run_render_pipeline(plan, tmp_path / "par", render_workers=4)
    par_filter = (tmp_path / "par" / "06_render" / "pl_filter_graph.txt").read_text(encoding="utf-8")
    assert par_filter == seq_filter  # chunk order and content identical regardless of worker count
    assert rec_par["slices"] == rec_seq["slices"]
    assert sum(len(v) for v in rec_par["slices"].values()) == 50
    dirs = rec_par["cap_dirs"]
    assert len(dirs) == len(set(dirs)) == len(rec_par["slices"]), "every chunk must get its own caption directory"


def test_one_failing_chunk_raises_and_names_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan = _plan(50, 45)
    _patch_render(monkeypatch, fail_chunk_first_seg="s12")  # chunk 1 starts at clip 12
    with pytest.raises(RuntimeError, match=r"chunk 001"):
        render_mod.run_render_pipeline(plan, tmp_path / "fail", render_workers=3)


# ------------------------------------------------------------------------------------------------
# 9. VFX cache: one render per digest, atomic publish, no half-written reads
# ------------------------------------------------------------------------------------------------
def _vfx_src(tmp_path: Path) -> Path:
    src = tmp_path / "bg.mp4"
    src.write_bytes(b"bg" * 64)
    return src


def test_concurrent_vfx_requests_render_once_and_publish_atomically(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Path] = []
    gate = threading.Barrier(4)

    def fake_dispatch(visual_effect, src, out_mp4, in_sec, dur, vfx_params, width, height, fps, grade):  # noqa: ANN001
        calls.append(out_mp4)
        time.sleep(0.05)
        out_mp4.write_bytes(b"\x00" * 20_000)
        return out_mp4

    monkeypatch.setattr(vfx_mod, "_dispatch_vfx_render", fake_dispatch)
    src = _vfx_src(tmp_path)
    cache = tmp_path / "cache"
    results: list[Any] = []
    lock = threading.Lock()

    def worker() -> None:
        gate.wait()
        out = vfx_mod.ensure_rendered_vfx_clip(str(src), 0.0, 2.0, "depth_title_behind_subject", {}, cache, width=320, height=180)
        with lock:
            results.append(out)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1, "same digest must be rendered exactly once"
    assert len({str(r) for r in results}) == 1 and all(r is not None and r.exists() for r in results)
    assert not [p for p in cache.iterdir() if p.name.startswith(".")], "temp files must not be left behind"


def test_failed_vfx_render_leaves_no_partial_cache_file(tmp_path: Path) -> None:
    final = tmp_path / "cache" / "vfx_demo.mp4"
    final.parent.mkdir(parents=True)

    def half_write_then_die(tmp: Path) -> Path:
        tmp.write_bytes(b"partial")
        raise RuntimeError("encoder crashed")

    with pytest.raises(RuntimeError):
        vfx_mod._render_vfx_atomically(final, half_write_then_die)
    assert not final.exists()
    assert not [p for p in final.parent.iterdir() if p.name.startswith(".")]


def test_vfx_render_returning_none_publishes_nothing(tmp_path: Path) -> None:
    final = tmp_path / "vfx_none.mp4"
    assert vfx_mod._render_vfx_atomically(final, lambda tmp: None) is None
    assert not final.exists()


def test_vfx_atomic_publish_replaces_existing_file_in_one_step(tmp_path: Path) -> None:
    final = tmp_path / "vfx_x.mp4"
    final.write_bytes(b"old" * 10)
    out = vfx_mod._render_vfx_atomically(final, lambda tmp: (tmp.write_bytes(b"new" * 10), tmp)[1])
    assert out == final and final.read_bytes() == b"new" * 10


def test_vfx_cache_lock_is_shared_per_path(tmp_path: Path) -> None:
    a = vfx_mod._vfx_cache_lock(tmp_path / "x.mp4")
    assert vfx_mod._vfx_cache_lock(tmp_path / "x.mp4") is a
    assert vfx_mod._vfx_cache_lock(tmp_path / "y.mp4") is not a


# ------------------------------------------------------------------------------------------------
# 10. Guard against accidental network or GPU-cloud imports in the crawler (existing rule, re-asserted here)
# ------------------------------------------------------------------------------------------------
def test_hardware_profile_module_is_stdlib_plus_yaml_only() -> None:
    src = Path(hp.__file__).read_text(encoding="utf-8")
    for banned in ("import psutil", "from psutil", "import requests", "import httpx", "import urllib.request", "import google", "import openai", "import anthropic"):
        assert banned not in src
    assert "drawtext" not in src and "subtitles=" not in src
