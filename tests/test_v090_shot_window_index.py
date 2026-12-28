"""Phase 1C tests: shot-window index (JSONL + SQLite), query/lock resolver, DiskGuard, rolling crawler, resume ledger."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml

from vidx.m03_intel import rolling_batch_crawler as rbc
from vidx.m03_intel import shot_window_index as swi
from vidx.m03_intel.shot_window_index import DiskFloorError, DiskGuard, PurgeRefusedError

GB = swi.GB


# --------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------
def mkwin(clip_key: str, idx: int, *, comb: float = 0.5, music: float = 0.0, dirs: dict[int, dict[str, Any]] | None = None,
          place: str | None = None) -> dict[str, Any]:
    w = swi.blank_window(clip_key, idx, idx * 2.0, idx * 2.0 + 2.0)
    w["arousal"]["combined"] = comb
    w["audio"]["music_score"] = music
    w["geo"]["place"] = place
    w["master"]["file"] = f"VID_{clip_key}.insv"
    for yaw, spec in (dirs or {}).items():
        d = next(x for x in w["directions"] if x["yaw"] == yaw)
        d["role"] = spec.get("role")
        d["role_conf"] = spec.get("role_conf", 0.8 if spec.get("role") else 0.0)
        d["usable"] = spec.get("usable", True)
        d["clarity"] = spec.get("clarity", 0.6)
        d["frame"] = f"frames/{clip_key}/w{idx:04d}_y{yaw:03d}.jpg"
        d["tags"].update(people_count=spec.get("people", 0), vehicle=spec.get("vehicle"), activity=spec.get("activity"),
                         animal=spec.get("animal"))
    return w


@pytest.fixture()
def db(tmp_path: Path) -> Path:
    return tmp_path / "03_intel" / "shot_window_index.sqlite"


def _seed_jeep_db(db: Path) -> None:
    wins = [
        # Dec 23 Kinnakorai villagers beside parked jeeps: a bare "jeep" query would return this
        mkwin("20251223_124", 1, comb=0.9, dirs={0: dict(role="village_people", people=2, vehicle="jeep")}),
        mkwin("20251223_124", 2, comb=0.9, dirs={0: dict(role="village_people", people=5, vehicle="jeep")}),  # wrong date
        # Dec 25 true candidates
        mkwin("20251225_199", 42, comb=0.58, music=0.61, dirs={0: dict(role="jeep_dance_party", people=5, vehicle="jeep", activity="dancing")}),
        mkwin("20251225_199", 43, comb=0.60, music=0.10, dirs={180: dict(role="jeep_dance_party", people=4, vehicle=None)}),
        mkwin("20251225_187", 3, comb=0.50, music=0.0, dirs={90: dict(role="village_people", people=3, vehicle="jeep")}),
        # near misses
        mkwin("20251225_200", 1, comb=0.99, music=0.9, dirs={0: dict(role="jeep_dance_party", people=2, vehicle="jeep")}),  # <3 people
        mkwin("20251225_200", 2, comb=0.99, music=0.9, dirs={0: dict(role="road_ahead", people=6, vehicle="motorbike")}),  # not jeep
        mkwin("20251225_200", 3, comb=0.99, music=0.9, dirs={0: dict(role="jeep_dance_party", people=6, vehicle="jeep", usable=False)}),
        mkwin("20251227_210", 1, comb=0.95, music=0.9, dirs={0: dict(role="jeep_dance_party", people=7, vehicle="jeep")}),  # wrong date
        mkwin("20251226_212", 5, comb=0.40, music=0.0, dirs={270: dict(role="jeep_dance_party", people=3, vehicle="jeep", activity="standing_on_vehicle")}),
    ]
    swi.upsert_windows(db, wins)


# --------------------------------------------------------------------------------------------------
# schema / keys
# --------------------------------------------------------------------------------------------------
def test_keys_and_schema_validation():
    assert swi.make_window_id("20251225_199", 42) == "20251225_199#w0042"
    assert swi.parse_window_id("20251225_199#w0042") == ("2025-12-25", 199, 42)
    assert swi.make_clip_key("2025-12-25", 7) == "20251225_007"
    assert swi.normalize_date("20251225") == "2025-12-25"
    assert swi.clarity_from_laplacian(310.4) == pytest.approx(0.6082, abs=1e-3)

    w = mkwin("20251225_199", 1)
    swi.validate_window(w)
    bad = json.loads(json.dumps(w))
    bad["directions"][0]["role"] = "dragon"
    with pytest.raises(swi.WindowSchemaError):
        swi.validate_window(bad)
    bad = json.loads(json.dumps(w))
    bad["directions"].pop()
    with pytest.raises(swi.WindowSchemaError):
        swi.validate_window(bad)
    bad = json.loads(json.dumps(w))
    bad["clip_key"] = "20251225_200"
    with pytest.raises(swi.WindowSchemaError):
        swi.validate_window(bad)
    assert set(swi.ROLES) >= {"road_ahead", "rider_selfie", "companion_group", "jeep_dance_party", "wildlife",
                              "landscape_vista", "camp_night", "village_people", "checkpost_officials", "interior", "unusable"}


# --------------------------------------------------------------------------------------------------
# SQLite upsert / query / JSONL
# --------------------------------------------------------------------------------------------------
def test_upsert_is_idempotent_and_replace_clips_drops_stale(db: Path):
    wins = [mkwin("20251225_199", i, dirs={0: dict(role="road_ahead")}) for i in range(4)]
    assert swi.upsert_windows(db, wins) == 4
    assert swi.upsert_windows(db, wins) == 4  # again: no duplicates
    assert len(swi.clip_windows(db, "20251225_199")) == 4
    swi.upsert_windows(db, wins[:2], replace_clips=True)
    assert [w["window_id"] for w in swi.clip_windows(db, "20251225_199")] == ["20251225_199#w0000", "20251225_199#w0001"]
    with swi.connect(db, readonly=True) as con:
        assert con.execute("SELECT COUNT(*) FROM directions").fetchone()[0] == 8  # cascade removed stale directions


def test_required_indexes_exist(db: Path):
    swi.init_db(db)
    with swi.connect(db, readonly=True) as con:
        cols = {}
        for r in con.execute("SELECT name FROM sqlite_master WHERE type='index' AND name NOT LIKE 'sqlite_%'"):
            cols[r["name"]] = [c["name"] for c in con.execute(f"PRAGMA index_info({r['name']})")]
    assert ["clip_key", "role", "date", "usable", "combined_arousal"] in cols.values()


def test_query_filters_ordering_and_dedupe(db: Path):
    swi.upsert_windows(db, [
        mkwin("20251225_199", 1, comb=0.9, dirs={0: dict(role="rider_selfie", clarity=0.9, people=1),
                                                 180: dict(role="rider_selfie", clarity=0.5, people=1)}),
        mkwin("20251225_199", 2, comb=0.4, dirs={0: dict(role="rider_selfie", clarity=0.95, people=2)}),
        mkwin("20251224_150", 3, comb=0.7, dirs={90: dict(role="wildlife", animal="elephant", clarity=0.7)}),
        mkwin("20251226_212", 4, comb=0.95, dirs={0: dict(role="rider_selfie", clarity=0.2, usable=False)}),
    ])
    hits = swi.query_windows(db, role="rider_selfie")
    assert [h["window_id"] for h in hits] == ["20251225_199#w0001", "20251225_199#w0002"]  # unusable excluded, arousal order
    assert hits[0]["yaw"] == 0 and hits[0]["clarity"] == 0.9  # one (best) direction per window
    assert [h["window_id"] for h in swi.query_windows(db, role="rider_selfie", prefer="clarity")][0] == "20251225_199#w0002"
    assert len(swi.query_windows(db, role="rider_selfie", one_per_window=False)) == 3
    assert [h["window_id"] for h in swi.query_windows(db, role="rider_selfie", people_min=2)] == ["20251225_199#w0002"]
    assert swi.query_windows(db, role="rider_selfie", min_clarity=0.93)[0]["window_id"] == "20251225_199#w0002"
    el = swi.query_windows(db, animal="elephant", date_from="2025-12-24", date_to="20251224")
    assert [h["window_id"] for h in el] == ["20251224_150#w0003"]
    assert swi.query_windows(db, date_from="2025-12-25", date_to="2025-12-25", limit=1, prefer="arousal")[0]["comb" "ined_arousal"] == 0.9
    assert swi.query_windows(db, usable_only=False, role="rider_selfie", prefer="arousal", limit=1)[0]["window_id"] == "20251226_212#w0004"
    with pytest.raises(ValueError):
        swi.query_windows(db, role="dragon")
    with pytest.raises(ValueError):
        swi.query_windows(db, prefer="vibes; DROP TABLE windows")


def test_jsonl_roundtrip_and_compile(tmp_path: Path, db: Path):
    jd = tmp_path / "shot_windows_v2"
    wins = [mkwin("20251225_199", i, comb=i / 10, dirs={0: dict(role="landscape_vista")}) for i in range(3)]
    p = swi.write_clip_jsonl(jd, "20251225_199", wins)
    assert p.name == "20251225_199.jsonl" and len(p.read_text().splitlines()) == 3
    assert swi.read_clip_jsonl(p)[2]["window_id"] == "20251225_199#w0002"
    other = [mkwin("20251226_212", 0, dirs={90: dict(role="wildlife", animal="horse")})]
    swi.write_clip_jsonl(jd, "20251226_212", other)
    assert swi.compile_jsonl_to_sqlite(jd, db) == {"clips": 2, "windows": 4}
    assert swi.compile_jsonl_to_sqlite(jd, db) == {"clips": 2, "windows": 4}  # rebuildable, idempotent
    assert len(swi.query_windows(db, role="landscape_vista", limit=10)) == 3
    with pytest.raises(swi.WindowSchemaError):
        swi.write_clip_jsonl(jd, "20251225_199", other)  # wrong clip


def test_apply_vlm_result_and_gpu_queue(db: Path):
    swi.upsert_windows(db, [mkwin("20251225_199", 1, dirs={0: dict(role=None, clarity=0.7)})])
    wid = "20251225_199#w0001"
    assert swi.enqueue_gpu_task(db, clip_key="20251225_199", kind="vlm_frame", path="frames/x.jpg", window_id=wid, yaw=0, priority=2)
    assert not swi.enqueue_gpu_task(db, clip_key="20251225_199", kind="vlm_frame", path="frames/x.jpg", window_id=wid, yaw=0)
    tasks = swi.pending_gpu_tasks(db, kind="vlm_frame")
    assert len(tasks) == 1
    swi.mark_gpu_task(db, tasks[0]["queue_id"], "done")
    assert swi.pending_gpu_tasks(db) == []
    swi.apply_vlm_result(db, wid, 0, role="wildlife", role_conf=0.9, tags={"animal": "elephant", "people_count": 0}, caption="tusker")
    assert swi.query_windows(db, role="wildlife", animal="elephant")[0]["window_id"] == wid
    with pytest.raises(swi.WindowSchemaError):
        swi.apply_vlm_result(db, wid, 0, role="alien", role_conf=1.0)
    swi.apply_vlm_result(db, wid, 0, role="unusable", role_conf=1.0)
    assert swi.query_windows(db, role="unusable") == []  # unusable directions are never selectable


# --------------------------------------------------------------------------------------------------
# Jeep Dance conjunction
# --------------------------------------------------------------------------------------------------
def test_jeep_dance_conjunction(db: Path):
    _seed_jeep_db(db)
    hits = swi.find_jeep_dance_candidates(db)
    ids = [h["window_id"] for h in hits]
    assert set(ids) == {"20251225_199#w0042", "20251225_199#w0043", "20251225_187#w0003", "20251226_212#w0005"}
    for h in hits:
        assert "2025-12-25" <= h["date"] <= "2025-12-26" and h["people_count"] >= 3
        assert h["vehicle"] == "jeep" or h["role"] == "jeep_dance_party"
    assert ids[0] == "20251225_199#w0042"  # music + dancing boost beats the slightly higher raw arousal of #w0043
    assert hits[0]["strict_activity"] is True and hits[0]["score"] > hits[1]["score"]
    # the Kinnakorai villagers (Dec 23, jeep, people>=3) must not leak in
    assert not any(i.startswith("20251223") for i in ids)
    # a naive "jeep" query would have returned them
    naive = swi.query_windows(db, vehicle="jeep", limit=50)
    assert any(h["clip_key"] == "20251223_124" for h in naive)


# --------------------------------------------------------------------------------------------------
# .lock.yaml resolver
# --------------------------------------------------------------------------------------------------
SPEC = """
title: Five Summits
chapters:
  - id: ch5
    beats:
      - id: jeep_dance
        query: {jeep_dance: true, pick: 2}
      - id: elephant
        query: {role: wildlife, animal: elephant, date: 2025-12-24, prefer: clarity}
      - id: nothing_here
        query: {role: checkpost_officials, date_from: 2025-12-21, date_to: 2025-12-27}
      - id: static_beat
        src: foo.mp4
"""


def _seed_lock_db(db: Path) -> None:
    _seed_jeep_db(db)
    swi.upsert_windows(db, [mkwin("20251224_150", 3, comb=0.7, dirs={90: dict(role="wildlife", animal="elephant", clarity=0.7)})])


def test_resolve_query_yaml_to_lock_is_reproducible(tmp_path: Path, db: Path):
    _seed_lock_db(db)
    spec = tmp_path / "ch5.yaml"
    spec.write_text(SPEC)
    lock1, lock2 = tmp_path / "a.lock.yaml", tmp_path / "b.lock.yaml"
    doc = swi.resolve_query_yaml_to_lock(spec, db, lock1)
    swi.resolve_query_yaml_to_lock(spec, db, lock2)
    assert lock1.read_bytes() == lock2.read_bytes()  # byte-identical: reproducible renders
    on_disk = yaml.safe_load(lock1.read_text())
    assert on_disk["schema"] == swi.LOCK_SCHEMA
    assert on_disk["spec"]["sha256"] == hashlib.sha256(spec.read_bytes()).hexdigest()
    beats = {b["beat_id"]: b for b in on_disk["resolved"]}
    assert set(beats) == {"jeep_dance", "elephant", "nothing_here"}  # `src:` beats are left alone
    assert [p["window_id"] for p in beats["jeep_dance"]["picks"]] == ["20251225_199#w0042", "20251225_199#w0043"]
    assert beats["elephant"]["picks"][0]["yaw"] == 90
    assert beats["nothing_here"]["status"] == "unresolved" and on_disk["unresolved"] == ["nothing_here"]
    assert on_disk["contact_sheet_frames"][0].endswith("w0042_y000.jpg")
    assert doc["index"]["windows"] == on_disk["index"]["windows"] > 0
    # changing the index changes the fingerprint
    swi.upsert_windows(db, [mkwin("20251225_300", 0, dirs={0: dict(role="road_ahead")})])
    swi.resolve_query_yaml_to_lock(spec, db, lock2)
    assert yaml.safe_load(lock2.read_text())["index"]["sha256"] != on_disk["index"]["sha256"]


def test_resolve_fail_closed(tmp_path: Path, db: Path):
    _seed_lock_db(db)
    spec = tmp_path / "s.yaml"
    spec.write_text("beats:\n  - id: b\n    query: {role: road_ahead, vibes: high}\n")
    with pytest.raises(ValueError, match="unknown query keys"):
        swi.resolve_query_yaml_to_lock(spec, db, tmp_path / "x.lock.yaml")
    spec.write_text("beats:\n  - id: b\n    query: {role: checkpost_officials}\n")
    with pytest.raises(swi.UnresolvedQueryError):
        swi.resolve_query_yaml_to_lock(spec, db, tmp_path / "y.lock.yaml", strict=True)
    assert (tmp_path / "y.lock.yaml").exists()  # lock still written for inspection


# --------------------------------------------------------------------------------------------------
# DiskGuard
# --------------------------------------------------------------------------------------------------
class FakeUsage:
    def __init__(self, free_gb: float, *, data_volume_missing: bool = False):
        self.free_gb = free_gb
        self.missing = data_volume_missing
        self.calls: list[str] = []

    def __call__(self, path: str):
        self.calls.append(path)
        if self.missing and path == swi.DATA_VOLUME:
            raise FileNotFoundError(path)
        return shutil._ntuple_diskusage(int(500 * GB), int((500 - self.free_gb) * GB), int(self.free_gb * GB))


def make_guard(tmp_path: Path, free_gb: float = 40.0, **kw) -> tuple[DiskGuard, Path, FakeUsage]:
    scratch = tmp_path / "scratch"
    scratch.mkdir(exist_ok=True)
    usage = FakeUsage(free_gb, data_volume_missing=kw.pop("data_volume_missing", False))
    kw.setdefault("probe_fn", lambda p: Path(p).exists())
    kw.setdefault("protected_roots", [tmp_path / "Desktop" / "DCIM"])
    return DiskGuard(10.0, scratch, usage_fn=usage, **kw), scratch, usage


def test_diskguard_floor_and_admission(tmp_path: Path):
    g, scratch, usage = make_guard(tmp_path, free_gb=14.0)
    assert usage.calls == [] and g.free_gb() == pytest.approx(14.0, abs=0.01)
    # v1.0: with a scratch_root the volume holding scratch is measured (external SSD), not the data volume
    assert usage.calls[0] == str(scratch)
    # free - file - est_out >= 10
    assert g.can_admit(2.0, 1.9).ok
    d = g.can_admit(2.0, 2.1)
    assert not d.ok and d.projected_free_gb == pytest.approx(9.9, abs=0.01) and "floor" in d.reason
    with pytest.raises(DiskFloorError):
        g.admit(4.0, 0.5)
    g.check_floor()
    low, _, _ = make_guard(tmp_path, free_gb=9.5)
    with pytest.raises(DiskFloorError):
        low.check_floor()
    assert low.breached.is_set()
    assert not low.can_admit(0.0, 0.0).ok  # even a zero-byte admission is refused below the floor


def test_diskguard_falls_back_to_root_volume(tmp_path: Path):
    # v1.0: the data-volume -> "/" fallback is the legacy path for a guard with no scratch_root (a scratch guard measures
    # its own volume, covered in test_v10_autoscaling_hardening.py).
    usage = FakeUsage(30.0, data_volume_missing=True)
    g = DiskGuard(10.0, None, usage_fn=usage, protected_roots=[])
    assert g.free_gb() == pytest.approx(30.0, abs=0.01)
    assert usage.calls == ["/System/Volumes/Data", "/"]


def test_diskguard_scratch_cap_and_oversize(tmp_path: Path):
    g, scratch, _ = make_guard(tmp_path, free_gb=60.0)
    (scratch / "a.bin").write_bytes(b"\0" * 1024)
    assert g.can_admit(4.9, 0.0).ok  # 4.9 GB fits next to a 1 KB file
    with (scratch / "big.bin").open("wb") as fh:
        fh.truncate(int(4.5 * GB))  # sparse
    assert not g.can_admit(1.0, 0.0).ok and "scratch cap" in g.can_admit(1.0, 0.0).reason
    (scratch / "big.bin").unlink()
    (scratch / "a.bin").unlink()
    assert g.can_admit(7.09, 1.0).ok and "oversize" in g.can_admit(7.09, 1.0).reason  # runs alone, >= 20 GB free
    tight, _, _ = make_guard(tmp_path, free_gb=19.0)
    d = tight.can_admit(7.09, 1.0)
    assert not d.ok and "20" in d.reason
    assert g.can_admit(0.0, 1.0, counts_toward_scratch=False).ok  # in-place DCIM read: outputs only


def test_diskguard_watchdog_trips(tmp_path: Path):
    g, _, usage = make_guard(tmp_path, free_gb=40.0)
    seen: list[float] = []
    hit = threading.Event()
    g.start_watchdog(0.02, on_breach=lambda f: (seen.append(f), hit.set()))
    usage.free_gb = 8.0
    assert hit.wait(2.0)
    g.stop_watchdog()
    assert g.breached.is_set() and seen and seen[0] < 10.0


def test_scratch_root_must_not_overlap_protected_paths(tmp_path: Path):
    dcim = tmp_path / "Desktop" / "DCIM"
    dcim.mkdir(parents=True)
    for bad in (dcim, dcim / "Camera01", tmp_path / "Desktop", Path("/"), Path.home()):
        with pytest.raises(ValueError):
            DiskGuard(10.0, bad, protected_roots=[dcim])
    DiskGuard(10.0, tmp_path / "scratch", protected_roots=[dcim])  # fine


def test_safe_purge_deletes_only_verified_scratch_file(tmp_path: Path):
    g, scratch, _ = make_guard(tmp_path)
    f = scratch / "batch1" / "VID_20251225_200843_00_199.insv"
    f.parent.mkdir()
    f.write_bytes(os.urandom(4096))
    md5 = hashlib.md5(f.read_bytes()).hexdigest()
    out = tmp_path / "out.mp4"
    out.write_bytes(b"x")
    res = g.safe_purge(f, expected_md5=md5, verified_outputs=[out])
    assert res.purged and not f.exists() and res.bytes_freed == 4096 and out.exists()


def test_safe_purge_refuses_outside_scratch_and_never_deletes(tmp_path: Path):
    g, scratch, _ = make_guard(tmp_path)
    dcim = tmp_path / "Desktop" / "DCIM" / "Camera01"
    dcim.mkdir(parents=True)
    master = dcim / "VID_20251221_065700_00_019.insv"
    master.write_bytes(os.urandom(2048))
    md5 = hashlib.md5(master.read_bytes()).hexdigest()
    out = tmp_path / "o.mp4"
    out.write_bytes(b"x")
    drive = tmp_path / "GoogleDrive" / "Originals"
    drive.mkdir(parents=True)
    drv = drive / "VID.insv"
    drv.write_bytes(b"d")
    sibling = tmp_path / "scratch_evil" / "f.insv"  # shares the string prefix "scratch" but is outside
    sibling.parent.mkdir()
    sibling.write_bytes(b"s")
    inside_dir = scratch / "adir"
    inside_dir.mkdir()
    traversal = scratch / ".." / "Desktop" / "DCIM" / "Camera01" / master.name
    link = scratch / "link.insv"
    link.symlink_to(master)
    dir_link = scratch / "dirlink"
    dir_link.symlink_to(dcim, target_is_directory=True)

    attempts = [master, drv, sibling, traversal, link, dir_link / master.name, scratch, inside_dir,
                scratch / "does_not_exist.insv", Path("/etc/hosts"), Path.home()]
    for victim in attempts:
        with pytest.raises(PurgeRefusedError):
            g.safe_purge(victim, expected_md5=md5, verified_outputs=[out])
    assert master.exists() and master.read_bytes() and drv.exists() and sibling.exists() and link.is_symlink()
    assert inside_dir.exists() and scratch.exists() and Path("/etc/hosts").exists()

    # no scratch_root configured -> nothing may ever be purged
    bare = DiskGuard(10.0, None, usage_fn=FakeUsage(50), protected_roots=[])
    with pytest.raises(PurgeRefusedError):
        bare.safe_purge(sibling, expected_md5="0", verified_outputs=[out])
    assert sibling.exists()


def test_safe_purge_requires_md5_and_probed_outputs(tmp_path: Path):
    g, scratch, _ = make_guard(tmp_path)
    f = scratch / "m.insv"
    f.write_bytes(os.urandom(1000))
    md5 = hashlib.md5(f.read_bytes()).hexdigest()
    out = tmp_path / "out.mp4"
    out.write_bytes(b"x")
    with pytest.raises(PurgeRefusedError, match="md5"):
        g.safe_purge(f, expected_md5="0" * 32, verified_outputs=[out])
    with pytest.raises(PurgeRefusedError, match="outputs"):
        g.safe_purge(f, expected_md5=md5, verified_outputs=[])
    with pytest.raises(PurgeRefusedError, match="ffprobe"):
        g.safe_purge(f, expected_md5=md5, verified_outputs=[tmp_path / "missing.mp4"])
    assert f.exists()
    failing, scratch2, _ = make_guard(tmp_path, probe_fn=lambda p: False)
    f2 = scratch2 / "m.insv"
    with pytest.raises(PurgeRefusedError, match="ffprobe"):
        failing.safe_purge(f2, expected_md5=md5, verified_outputs=[out])
    assert f.exists()
    assert g.safe_purge(f, expected_md5=md5, verified_outputs=[], require_outputs=False).purged


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")
def test_safe_purge_uses_real_ffprobe(tmp_path: Path):
    good = tmp_path / "good.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=5", "-t", "1", str(good)], check=True)
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video")
    assert swi.ffprobe_ok(good) and not swi.ffprobe_ok(junk) and not swi.ffprobe_ok(tmp_path / "none.mp4")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    g = DiskGuard(10.0, scratch, usage_fn=FakeUsage(50), protected_roots=[])
    f = scratch / "m.insv"
    f.write_bytes(b"abc")
    md5 = hashlib.md5(b"abc").hexdigest()
    with pytest.raises(PurgeRefusedError):
        g.safe_purge(f, expected_md5=md5, verified_outputs=[junk])
    assert f.exists()
    assert g.safe_purge(f, expected_md5=md5, verified_outputs=[good]).purged


# --------------------------------------------------------------------------------------------------
# ffmpeg command builders & policy helpers
# --------------------------------------------------------------------------------------------------
def test_index_decode_and_extract_commands(tmp_path: Path):
    cmd = rbc.build_index_decode_cmd(Path("/m/VID.insv"), tmp_path / "f", tmp_path / "a.flac", roll_cmd_path=tmp_path / "r.cmd")
    joined = " ".join(cmd)
    assert cmd[cmd.index("-hwaccel") + 1] == "videotoolbox"
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert graph.startswith("[0:v:1][0:v:0]hstack[i]") and "fps=0.5" in graph and "split=4" in graph
    assert graph.index("fps=0.5") < graph.index("sendcmd") < graph.index("split=4")
    for k, yaw in enumerate(swi.YAWS):
        assert f"v360@lvl{k}=input=dfisheye" in graph and f"yaw={rbc.ffmpeg_yaw(yaw)}:" in graph
    assert "h_fov=100" in graph and "w=640:h=360" in graph
    assert joined.count("_y000.jpg") == 1 and "flac" in joined and "-ar 48000" in joined

    no_roll = rbc.build_index_decode_cmd(Path("/m/VID.insv"), tmp_path / "f", None, hwaccel=None, has_audio=False)
    assert "-hwaccel" not in no_roll and "sendcmd" not in no_roll[no_roll.index("-filter_complex") + 1] and "flac" not in " ".join(no_roll)

    ex = rbc.build_extract_cmd(Path("/m/VID.insv"), tmp_path / "o.mp4", t0=10.0, dur=6.0, yaw=180, roll_cmd_path=tmp_path / "r.cmd")
    g = ex[ex.index("-filter_complex") + 1]
    assert g.startswith("[0:v:1][0:v:0]hstack") and "yaw=180" in g and "w=1920:h=1080" in g and "ih_fov=193" in g
    assert ex[ex.index("-c:v") + 1] == "hevc_videotoolbox" and ex[ex.index("-b:v") + 1] == "6000k"
    assert ex.index("-ss") < ex.index("-i")  # input seeking


def test_ffmpeg_yaw_normalisation():
    assert [rbc.ffmpeg_yaw(y) for y in swi.YAWS] == [0.0, 90.0, 180.0, -90.0]


def test_sendcmd_fanout_and_roll_lookup():
    text = "0.000 v360@lvl roll 1.00;\n0.500 v360@lvl roll -2.50;\n"
    out = rbc.fanout_sendcmd(text, "v360@lvl", 4)
    lines = out.splitlines()
    assert len(lines) == 8 and lines[0] == "0.000 v360@lvl0 roll 1.00;" and lines[3] == "0.000 v360@lvl3 roll 1.00;"
    assert rbc.roll_at(text, 0.2) == 1.0 and rbc.roll_at(text, 0.7) == -2.5 and rbc.roll_at("", 3) == 0.0


def test_plan_segments_merges_adjacent_same_yaw():
    def w(i, yaws):
        d = mkwin("20251225_199", i)
        d["signals"] = {"extract_yaws": yaws}
        return d

    segs = rbc.plan_segments([w(0, [0]), w(1, [0, 180]), w(2, [0]), w(3, []), w(4, [0])])
    got = [(s.yaw, s.first_idx, s.last_idx, s.t0, s.t1) for s in segs]
    assert got == [(0, 0, 2, 0.0, 6.0), (180, 1, 1, 2.0, 4.0), (0, 4, 4, 8.0, 10.0)]


def test_dense_period_and_vlm_policy():
    assert rbc.is_dense_period("2025-12-24T09:00:00+05:30")
    assert not rbc.is_dense_period("2025-12-25T16:29:59+05:30") and rbc.is_dense_period("2025-12-25T16:30:00+05:30")
    assert rbc.is_dense_period("2025-12-26T14:59:00+05:30") and not rbc.is_dense_period("2025-12-26T15:00:01+05:30")
    assert not rbc.is_dense_period("2025-12-22T10:00:00+05:30") and not rbc.is_dense_period(None)

    def win(idx, speed, **kw):
        x = mkwin("20251222_100", idx, dirs={y: dict(role=None, clarity=0.6) for y in swi.YAWS})
        x["wall_clock"] = kw.get("wall", "2025-12-22T10:00:00+05:30")
        x["motion"]["speed"] = speed
        x["audio"]["music_score"] = kw.get("music", 0.0)
        x["signals"] = {"faces_max": kw.get("faces", 0), "novelty": 0.0, "fire": 0.0,
                        "direction_scores": {"0": 0.9, "90": 0.1, "180": 0.5, "270": 0.2}}
        return x

    assert rbc.vlm_yaws_for_window(win(0, 0.6)) == ([0], 0)  # riding, even window: one angle
    assert rbc.vlm_yaws_for_window(win(1, 0.6)) == ([], 0)  # riding, odd window: skipped (1 angle per 4 s)
    assert rbc.vlm_yaws_for_window(win(1, 0.0)) == ([0, 180], 1)  # stopped: best two
    assert rbc.vlm_yaws_for_window(win(1, 0.6, faces=2))[0] == [0, 90, 180, 270]  # people >= 2: all four
    assert rbc.vlm_yaws_for_window(win(1, 0.6, music=0.7))[0] == [0, 90, 180, 270]
    assert rbc.vlm_yaws_for_window(win(1, 0.6, wall="2025-12-24T12:00:00+05:30"))[0] == [0, 90, 180, 270]


def test_relative_peaks_do_not_saturate():
    assert rbc.relative_peak_mask([1.0] * 8, 0.35) == [False] * 8  # constant/saturated -> no peaks
    assert rbc.relative_peak_mask([0.1, 0.1, 0.1, 0.9, 0.1, 0.1, 0.1, 0.1], 0.35) == [False, False, False, True] + [False] * 4
    assert rbc.relative_peak_mask([0.2, 0.5, 0.9, 1.0, 0.3, 0.6, 0.95, 0.4], 0.35) == [False, False, False, True, False, False, True, False]  # q75 = 0.9125
    assert rbc.relative_peak_mask([0.2, 0.9], 0.35) == [False, True]  # too short for percentiles: absolute floor


def test_parse_master_name():
    i = rbc.parse_master_name("VID_20251225_200843_00_199.insv")
    assert i["clip_key"] == "20251225_199" and i["wall_clock_start"] == "2025-12-25T20:08:43+05:30" and i["source_kind"] == "insv"
    assert rbc.parse_master_name("VID_20251222_065702_10_071.mp4")["source_kind"] == "mp4_single_lens"
    assert rbc.parse_master_name("LRV_20251216_214902_01_004.lrv") is None


# --------------------------------------------------------------------------------------------------
# Crawler with a fake ffmpeg: ledger resume, modes, $0 guardrail
# --------------------------------------------------------------------------------------------------
SRC_DURATION = 6.0  # -> windows at 0, 2, 4


class FakeFfmpeg:
    """Stands in for ffmpeg: writes JPEGs / FLAC / MP4 stubs for the commands the crawler builds."""

    def __init__(self, fail_on_clip: str | None = None):
        self.cmds: list[list[str]] = []
        self.env_seen: list[str | None] = []
        self.fail_on_clip = fail_on_clip
        self.durations: dict[str, float] = {}

    def __call__(self, cmd):
        cmd = list(cmd)
        self.cmds.append(cmd)
        self.env_seen.append(os.environ.get("GEMINI_API_KEY"))
        if self.fail_on_clip and any(self.fail_on_clip in c for c in cmd):
            raise rbc.CrawlerError("simulated ffmpeg crash")
        rng = np.random.default_rng(1)
        jpgs = [c for c in cmd if c.endswith(".jpg")]
        if jpgs:
            for pat in jpgs:
                for i in range(3):
                    p = Path(pat.replace("%04d", f"{i:04d}"))
                    p.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(p), rng.integers(0, 255, (90, 160, 3), dtype=np.uint8))
        if any(c.endswith(".flac") for c in cmd):
            Path(next(c for c in cmd if c.endswith(".flac"))).write_bytes(b"fLaC-stub")
        mp4 = [c for c in cmd if c.endswith(".mp4")]
        if mp4:
            Path(mp4[0]).write_bytes(b"mp4-stub")
            self.durations[mp4[0]] = float(cmd[cmd.index("-t") + 1])

    def probe(self, path):
        p = str(path)
        if p in self.durations:
            return {"duration": self.durations[p], "height": 1080, "width": 1920, "fps": 30.0, "n_video": 1, "has_audio": True}
        return {"duration": SRC_DURATION, "height": 2880, "width": 2880, "fps": 29.97, "n_video": 2, "has_audio": True}


def make_master(dir_: Path, name: str = "VID_20251225_200843_00_199.insv", payload: bytes | None = None) -> Path:
    dir_.mkdir(parents=True, exist_ok=True)
    p = dir_ / name
    p.write_bytes(payload if payload is not None else os.urandom(8192))
    return p


def make_crawler(tmp_path: Path, ff: FakeFfmpeg, *, free_gb: float = 80.0) -> tuple[rbc.RollingBatchCrawler, Path]:
    proj = tmp_path / "proj"
    scratch = tmp_path / "scratch"
    scratch.mkdir(exist_ok=True)
    guard = DiskGuard(10.0, scratch, usage_fn=FakeUsage(free_gb), probe_fn=lambda p: Path(p).exists(),
                      protected_roots=[tmp_path / "Desktop" / "DCIM"])
    cfg = rbc.CrawlerConfig(project_dir=proj, scratch_root=scratch)
    c = rbc.RollingBatchCrawler(cfg, guard=guard, runner=ff, face_fn=lambda img: 2, audio_fn=lambda f, a, b: {
        "prebaked_music_tonality_score": 0.7, "speech_band_snr_db": 15.0, "wind_rumble_ratio": 0.1, "rms_db": -20.0,
        "laughter_or_exclamation_peaks": [{"t_sec": 2.5}], "clean_breath_cut_points_sec": [4.5],
    }, probe_fn=ff.probe, roll_fn=lambda *a: None)
    return c, proj


def test_local_mode_indexes_in_place_and_never_touches_master(tmp_path: Path):
    dcim = tmp_path / "Desktop" / "DCIM" / "Camera01"
    master = make_master(dcim)
    before = master.read_bytes()
    ff = FakeFfmpeg()
    c, proj = make_crawler(tmp_path, ff)
    src = rbc.make_source(master, where="local_dcim", chapter_hint="ch5")
    (res,) = c.run_local_dcim_mode1([src])
    assert res.status == "verified" and res.windows == 3 and res.kept_windows == 3 and not res.purged
    assert master.exists() and master.read_bytes() == before  # read in place, never copied/purged
    assert not any(str(master.parent) in str(p) for p in (tmp_path / "scratch").rglob("*"))
    # outputs: JSONL + SQLite + flat_streams_v2 + GPU queue
    jl = proj / "03_intel" / "shot_windows_v2" / "20251225_199.jsonl"
    assert len(swi.read_clip_jsonl(jl)) == 3
    db = proj / "03_intel" / "shot_window_index.sqlite"
    wins = swi.clip_windows(db, "20251225_199")
    w0 = wins[0]
    assert w0["window_id"] == "20251225_199#w0000" and w0["chapter_hint"] == "ch5" and w0["master"]["hstack"] == "1-0"
    assert w0["master"]["md5"] == hashlib.md5(before).hexdigest() and w0["wall_clock"] == "2025-12-25T20:08:43+05:30"
    assert wins[1]["wall_clock"] == "2025-12-25T20:08:45+05:30" and wins[1]["audio"]["laughter_peaks"] == [2.5]
    assert wins[2]["audio"]["breath_cuts"] == [4.5]
    assert [d["yaw"] for d in w0["directions"]] == [0, 90, 180, 270] and all(d["usable"] for d in w0["directions"])
    assert w0["directions"][0]["frame"] == "frames/20251225_199/w0000_y000.jpg"
    assert (proj / "03_intel" / "frames" / "20251225_199" / "w0002_y270.jpg").exists()
    assert w0["extract"]["status"] == "kept" and w0["extract"]["path"].startswith("01_flat_streams_v2/")
    assert "people" in w0["signals"]["keep_reasons"] and "music" in w0["signals"]["keep_reasons"]
    assert w0["arousal"]["combined"] > 0
    flat = sorted((proj / "01_flat_streams_v2").glob("*.mp4"))
    assert 1 <= len(flat) <= 8  # best 1-2 angles per window, adjacent windows with the same yaw merged
    queue = swi.pending_gpu_tasks(db, limit=1000)
    assert sum(1 for t in queue if t["kind"] == "whisper_flac") == 1
    assert sum(1 for t in queue if t["kind"] == "vlm_frame") == 12  # faces>=2 / music => dense: 3 windows x 4 yaws
    # hstack lens order & hwaccel on every ffmpeg launch
    for cmd in ff.cmds:
        assert "[0:v:1][0:v:0]hstack" in cmd[cmd.index("-filter_complex") + 1] and "videotoolbox" in cmd
    # nothing in the scratch tree was created by a local run
    assert list((tmp_path / "scratch").iterdir()) == []


def test_ledger_resume_skips_verified_and_reprocesses_on_md5_or_pipeline_change(tmp_path: Path, monkeypatch):
    dcim = tmp_path / "dcim"
    a = make_master(dcim, "VID_20251225_200843_00_199.insv")
    b = make_master(dcim, "VID_20251225_201000_00_200.insv")
    ff = FakeFfmpeg()
    c, proj = make_crawler(tmp_path, ff)
    srcs = [rbc.make_source(p, where="local_dcim") for p in (a, b)]
    r1 = c.run_local_dcim_mode1(srcs)
    assert [r.status for r in r1] == ["verified", "verified"]
    n_cmds = len(ff.cmds)

    # a fresh crawler process resumes: nothing is re-run
    c2, _ = make_crawler(tmp_path, ff)
    r2 = c2.run_local_dcim_mode1(srcs)
    assert [r.status for r in r2] == ["skipped_done", "skipped_done"] and len(ff.cmds) == n_cmds
    assert r2[0].windows == 3

    # content changed (new md5) -> reprocessed, only that clip
    a.write_bytes(os.urandom(9000))
    r3 = c2.run_local_dcim_mode1(srcs)
    assert [r.status for r in r3] == ["verified", "skipped_done"] and len(ff.cmds) > n_cmds
    led = c2.ledger.rows()
    assert sum(1 for r in led if r["event"] == "clip_verified" and r["clip_key"] == "20251225_199") == 2
    assert c2.ledger.is_done("20251225_199", hashlib.md5(a.read_bytes()).hexdigest())

    # pipeline version bump -> everything is stale
    n = len(ff.cmds)
    monkeypatch.setattr(rbc, "PIPELINE_VERSION", "idx-9.9")
    r4 = c2.run_local_dcim_mode1(srcs)
    assert [r.status for r in r4] == ["verified", "verified"] and len(ff.cmds) > n


def test_ledger_survives_torn_line_and_crash_mid_batch(tmp_path: Path):
    dcim = tmp_path / "dcim"
    a = make_master(dcim, "VID_20251225_200843_00_199.insv")
    b = make_master(dcim, "VID_20251225_201000_00_200.insv")
    srcs = [rbc.make_source(p, where="local_dcim") for p in (a, b)]
    crashing = FakeFfmpeg(fail_on_clip="_00_200.insv")  # fails while writing clip B's frames
    c, proj = make_crawler(tmp_path, crashing)
    r1 = c.run_local_dcim_mode1(srcs)
    assert [r.status for r in r1] == ["verified", "failed"]
    assert "simulated ffmpeg crash" in r1[1].reason
    # simulate a hard kill mid-append: torn trailing JSON line
    with c.ledger.path.open("a") as fh:
        fh.write('{"event": "clip_verified", "clip_key": "20251225_2')
    healthy = FakeFfmpeg()
    c2, _ = make_crawler(tmp_path, healthy)
    r2 = c2.run_local_dcim_mode1(srcs)
    assert [r.status for r in r2] == ["skipped_done", "verified"]  # resumes at clip B only
    assert not any("199" in " ".join(cmd) for cmd in healthy.cmds)
    assert c2.ledger.failure_count("20251225_200", "exception") == 1


def test_remote_mode_verifies_md5_and_purges_only_scratch_master(tmp_path: Path):
    dcim_master = make_master(tmp_path / "Desktop" / "DCIM" / "Camera01", "VID_20251221_065700_00_019.insv")
    scratch = tmp_path / "scratch"
    ff = FakeFfmpeg()
    c, proj = make_crawler(tmp_path, ff)
    payload = os.urandom(5000)
    s_master = make_master(scratch / "R01", "VID_20251225_200843_00_199.insv", payload)
    other = make_master(scratch / "R01", "VID_20251225_201000_00_200.insv")  # stays: not in the batch
    md5 = hashlib.md5(payload).hexdigest()
    (res,) = c.run_remote_drive_batch([rbc.make_source(s_master, where="drive_scratch", expected_md5=md5)])
    assert res.status == "verified" and res.purged
    assert not s_master.exists()  # scratch master purged
    assert other.exists() and dcim_master.exists()  # nothing else touched
    events = [r["event"] for r in c.ledger.rows()]
    assert events.index("clip_verified") < events.index("scratch_purged")  # ledger first, then purge
    assert (proj / "01_flat_streams_v2").glob("*.mp4") and swi.clip_windows(proj / "03_intel" / "shot_window_index.sqlite", "20251225_199")


def test_remote_mode_md5_mismatch_keeps_file_and_records_failure(tmp_path: Path):
    ff = FakeFfmpeg()
    c, proj = make_crawler(tmp_path, ff)
    s = make_master(tmp_path / "scratch" / "R01", payload=os.urandom(3000))
    (res,) = c.run_remote_drive_batch([rbc.make_source(s, where="drive_scratch", expected_md5="0" * 32)])
    assert res.status == "failed" and res.reason == "md5_mismatch" and not res.purged
    assert s.exists() and ff.cmds == []  # nothing decoded, nothing deleted
    assert c.ledger.failure_count("20251225_199", "md5_mismatch") == 1
    (res2,) = c.run_remote_drive_batch([rbc.make_source(s, where="drive_scratch", expected_md5="1" * 32)])
    assert c.ledger.failure_count("20251225_199", "md5_mismatch") == 2  # lets the orchestrator abort after two


def test_remote_resume_purges_leftover_scratch_master_after_crash(tmp_path: Path):
    """Verified + ledgered, then killed before the purge: resume must purge without re-decoding."""
    ff = FakeFfmpeg()
    c, proj = make_crawler(tmp_path, ff)
    payload = os.urandom(2000)
    s = make_master(tmp_path / "scratch" / "R01", payload=payload)
    md5 = hashlib.md5(payload).hexdigest()
    src = rbc.make_source(s, where="drive_scratch", expected_md5=md5)
    r = c.process_clip(src, purge_scratch=False)  # ledger written, scratch master left behind
    assert r.status == "verified" and s.exists()
    n = len(ff.cmds)
    c2, _ = make_crawler(tmp_path, ff)
    (r2,) = c2.run_remote_drive_batch([src])
    assert r2.status == "skipped_done" and r2.purged and not s.exists() and len(ff.cmds) == n


def test_remote_mode_rejects_files_outside_scratch_and_local_mode_never_purges(tmp_path: Path):
    ff = FakeFfmpeg()
    c, _ = make_crawler(tmp_path, ff)
    outside = make_master(tmp_path / "Desktop" / "DCIM" / "Camera01", "VID_20251221_065700_00_019.insv")
    with pytest.raises(ValueError):
        c.run_remote_drive_batch([rbc.make_source(outside, where="drive_scratch", expected_md5="x")])
    with pytest.raises(ValueError):
        c.run_remote_drive_batch([rbc.make_source(outside, where="local_dcim", expected_md5="x")])
    with pytest.raises(rbc.CrawlerError):
        c.process_clip(rbc.make_source(outside, where="local_dcim"), purge_scratch=True)
    with pytest.raises(ValueError):
        c.run_local_dcim_mode1([rbc.make_source(tmp_path / "scratch" / "x" / "VID_20251225_200843_00_199.insv", where="drive_scratch")])
    assert outside.exists() and ff.cmds == []


def test_disk_floor_aborts_batch_before_any_ffmpeg(tmp_path: Path):
    dcim = tmp_path / "dcim"
    a = make_master(dcim, "VID_20251225_200843_00_199.insv")
    ff = FakeFfmpeg()
    c, _ = make_crawler(tmp_path, ff, free_gb=10.0)  # exactly at the floor, any output estimate breaks it
    with pytest.raises(DiskFloorError):
        c.run_local_dcim_mode1([rbc.make_source(a, where="local_dcim")])
    assert ff.cmds == [] and a.exists()
    c2, _ = make_crawler(tmp_path, ff, free_gb=9.0)
    with pytest.raises(DiskFloorError):
        c2._run(["ffmpeg", "-version"])  # per-launch check
    assert ff.cmds == []


def test_single_lens_mp4_is_skipped_not_decoded(tmp_path: Path):
    ff = FakeFfmpeg()
    c, _ = make_crawler(tmp_path, ff)
    m = make_master(tmp_path / "dcim", "VID_20251222_065702_10_071.mp4")
    (r,) = c.run_local_dcim_mode1([rbc.make_source(m, where="local_dcim")])
    assert r.status == "skipped_unsupported" and ff.cmds == []


def test_zero_cost_guardrail_hides_gemini_key_and_restores(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "sk-should-never-be-used")
    monkeypatch.setenv("GOOGLE_API_KEY", "also-hidden")
    dcim = tmp_path / "Desktop" / "DCIM"
    make_master(dcim / "Camera01")
    ff = FakeFfmpeg()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    guard = DiskGuard(0.0, scratch, usage_fn=FakeUsage(80), probe_fn=lambda p: True, protected_roots=[])
    results = rbc.crawl(
        "local_dcim_mode1", tmp_path / "proj", dcim_dir=dcim, scratch_root=scratch, min_free_gb=0.0,
        guard=guard, runner=ff, face_fn=lambda i: 1, audio_fn=lambda *a: {}, probe_fn=ff.probe, roll_fn=lambda *a: None,
    )
    assert [r.status for r in results] == ["verified"]
    assert ff.env_seen and all(v is None for v in ff.env_seen)  # invisible during the crawl
    assert os.environ["GEMINI_API_KEY"] == "sk-should-never-be-used"  # restored afterwards
    with rbc.zero_cost_env():
        assert "GEMINI_API_KEY" not in rbc.scrubbed_env() and os.environ.get("GEMINI_API_KEY") is None
        rbc.assert_zero_cost()
    with pytest.raises(rbc.CrawlerError):
        rbc.assert_zero_cost()  # key visible outside the guard -> the assertion trips
    with pytest.raises(ValueError):
        rbc.crawl("nope", tmp_path)


def test_crawler_source_has_no_cloud_clients():
    src = Path(rbc.__file__).read_text() + Path(swi.__file__).read_text()
    assert not re.search(r"^\s*(import|from)\s+(google|genai|openai|anthropic|requests|httpx|urllib\.request)", src, re.M)
    assert not re.search(r"(environ\[|environ\.get\(|getenv\()\s*['\"]GEMINI", src)


def test_discover_local_dcim_mode1_from_audit_plan(tmp_path: Path):
    dcim = tmp_path / "DCIM" / "Camera01"
    keep = make_master(dcim, "VID_20251221_065700_00_019.insv")
    make_master(dcim, "VID_20251216_214902_00_004.insv")  # Christmas Dec 16: not in the plan
    empty = make_master(dcim, "VID_20251223_111000_00_111.insv", b"")
    plan = {
        "clip_table": [{"clip": "20251221_019", "chapter": "CH1"}],
        "runtime": {"mode1": {"manifest": [
            {"source": "local_dcim_read_in_place", "master_name": keep.name},
            {"source": "local_dcim_read_in_place", "master_name": "VID_20251221_065607_00_018.insv"},  # not on disk
            {"source": "local_dcim_read_in_place", "master_name": empty.name},  # 0 bytes
            {"source": "drive_download", "master_name": "VID_20251224_100000_00_150.insv"},
        ]}},
    }
    pj = tmp_path / "plan.json"
    pj.write_text(json.dumps(plan))
    srcs = rbc.discover_local_dcim_mode1(tmp_path / "DCIM", pj)
    assert [s.clip_key for s in srcs] == ["20251221_019"] and srcs[0].chapter_hint == "ch1" and srcs[0].where == "local_dcim"
    fallback = rbc.discover_local_dcim_mode1(tmp_path / "DCIM")
    assert [s.clip_key for s in fallback] == ["20251221_019"]  # Dec 16 outside the trip window, 0-byte skipped


# --------------------------------------------------------------------------------------------------
# Real ffmpeg end-to-end on a tiny synthetic dual-fisheye "insv"
# --------------------------------------------------------------------------------------------------
def _ffmpeg_has_filters() -> bool:
    if shutil.which("ffmpeg") is None:
        return False
    out = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True).stdout
    return " v360 " in out and " sendcmd " in out


@pytest.mark.skipif(not _ffmpeg_has_filters(), reason="ffmpeg with v360+sendcmd required")
def test_real_ffmpeg_end_to_end_on_synthetic_dual_stream(tmp_path: Path):
    master = tmp_path / "dcim" / "VID_20251225_200843_00_199.insv"
    master.parent.mkdir()
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=384x384:rate=10", "-f", "lavfi", "-i",
         "testsrc=size=384x384:rate=10", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
         "-map", "0:v", "-map", "1:v", "-map", "2:a", "-t", "5", "-c:v", "mpeg4", "-c:a", "aac", "-f", "mp4", str(master)],
        check=True,
    )
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    guard = DiskGuard(0.0, scratch, usage_fn=FakeUsage(80), protected_roots=[])
    cfg = rbc.CrawlerConfig(project_dir=tmp_path / "proj", scratch_root=scratch, min_free_gb=0.0, hwaccel=None, vcodec="mpeg4",
                            bitrate_k=2000)
    c = rbc.RollingBatchCrawler(cfg, guard=guard, face_fn=lambda img: 1)  # real ffmpeg, real audio signals, real imu_gyro
    (res,) = c.run_local_dcim_mode1([rbc.make_source(master, where="local_dcim")])
    assert res.status == "verified", res.reason
    assert res.windows == 3  # 5 s at 0.5 fps -> frames at 0, 2, 4
    db = tmp_path / "proj" / "03_intel" / "shot_window_index.sqlite"
    wins = swi.clip_windows(db, "20251225_199")
    assert len(wins) == 3
    for w in wins:
        for d in w["directions"]:
            img = cv2.imread(str(tmp_path / "proj" / "03_intel" / d["frame"]))
            assert img is not None and img.shape[:2] == (360, 640)
    flac = tmp_path / "proj" / "03_intel" / "audio_flac" / "20251225_199.flac"
    assert flac.exists() and swi.ffprobe_ok(flac, require_video=False)
    outs = sorted((tmp_path / "proj" / "01_flat_streams_v2").glob("*.mp4"))
    assert outs
    for o in outs:
        info = rbc.probe_media(o)
        assert info["height"] == 1080 and info["width"] == 1920 and info["duration"] > 1.0
    assert master.exists()
    assert c.ledger.is_done("20251225_199", hashlib.md5(master.read_bytes()).hexdigest())
