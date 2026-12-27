import hashlib
import json
import subprocess

import numpy as np
import pytest

import assemble_explainer as A


def make_clip(path, seconds, w=1280, h=720, audio=False):
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=s={w}x{h}:r=30:d={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=d={seconds}", "-shortest"]
    subprocess.run(cmd + ["-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast", str(path)], check=True)


def frames(path, w=1280, h=720):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def window_clip(tmp_path, plan, insert_secs, shown):
    """Run the real window filters over a black 1920x1080 base for `shown` s and return its decoded frames."""
    src = tmp_path / f"in_{insert_secs}.mp4"
    make_clip(src, insert_secs)
    res = A.InsertRes("scene_03", "R_test", "P0", "stage", 0.0, 1.0, 0.0, shown, "real", path=src, tag="REAL FOOTAGE · test")
    art = A.draw_window_art(A.zone(plan, "stage"), 28, A.ACCENTS["cyan"], res.tag, tmp_path / "art", "t")
    el = A.WindowEl(res, A.zone(plan, "stage"), art)
    args, graph = A.window_filters(el, 1, 30, "bg0", "out")
    out = tmp_path / f"win_{insert_secs}.mp4"
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c=black:s=1920x1080:r=30:d={shown}",
           *map(str, args), "-filter_complex", ";".join(["[0:v]format=yuv420p[bg0]", *graph]), "-map", "[out]",
           "-t", str(shown), "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0", "-pix_fmt", "yuv444p", str(out)]
    subprocess.run(cmd, check=True)
    return frames(out, 1920, 1080)


def test_insert_longer_than_slot_is_trimmed(tmp_path, plan):
    f = window_clip(tmp_path, plan, 6.0, 2.0)
    assert len(f) == 60                                            # exactly the shown span, nothing of the extra 4 s


def test_insert_shorter_than_slot_holds_last_frame(tmp_path, plan):
    f = window_clip(tmp_path, plan, 1.0, 2.5)
    assert len(f) == 75
    box = (slice(300, 700), slice(200, 1000))
    assert np.abs(f[40][box].astype(int) - f[60][box].astype(int)).mean() < 0.5      # frozen on the held last frame (clip ended at 1 s)
    assert np.abs(f[15][box].astype(int) - f[28][box].astype(int)).mean() > 1.0      # but it moved while the clip played


def test_window_has_rounded_corners_and_edge(tmp_path, plan):
    f = window_clip(tmp_path, plan, 3.0, 2.0)[45]
    x, y, w, h = (int(v) for v in A.zone(plan, "stage"))
    assert f[y + 2, x + 2].sum() < 40                              # corner pixel is outside the 28 px radius: base shows through
    assert f[y + h // 2, x + w // 2].sum() > 60                    # inside: the test pattern


def write_manifest(root, entries):
    (root / "inserts" / "out").mkdir(parents=True, exist_ok=True)
    (root / "inserts" / "out" / "manifest.json").write_text(json.dumps({"version": "inserts-1.0", "inserts": entries}))


def good_entry(root, iid, tier="P0", **over):
    f = root / "inserts" / "out" / f"{iid}.mp4"
    f.parent.mkdir(parents=True, exist_ok=True)
    make_clip(f, 1.0)
    e = {"id": iid, "file": f.name, "kind": "diagram", "tier": tier, "duration_sec": 1.0, "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
         "tag": "DIAGRAM · test", "provenance": [], "status": "final"}
    e.update(over)
    return e


@pytest.fixture()
def sandbox(tmp_path, monkeypatch, plan):
    monkeypatch.setattr(A, "HERE", tmp_path)
    monkeypatch.setattr(A, "WORK", tmp_path / "work")
    return tmp_path


def test_missing_required_tier_fails_closed(sandbox, plan, frozen):
    _, errors = A.resolve_inserts(plan, frozen[0], require_tier="P0", allow_stubs=False)
    assert errors and all("required" in e for e in errors) and len(errors) == 14


def test_non_required_tier_is_simply_absent(sandbox, plan, frozen):
    out, errors = A.resolve_inserts(plan, frozen[0], require_tier="none", allow_stubs=False)
    assert errors == [] and all(r.status == "absent" for rows in out.values() for r in rows)
    assert A.live_inserts(out["scene_01"]) == []


def test_hash_mismatch_is_always_fatal(sandbox, plan, frozen):
    write_manifest(sandbox, [good_entry(sandbox, "D00_pipeline_overview", sha256="0" * 64)])
    _, errors = A.resolve_inserts(plan, frozen[0], require_tier="none", allow_stubs=False)
    assert any("sha256 mismatch" in e for e in errors)


def test_good_entry_is_real_and_stub_status_is_not(sandbox, plan, frozen):
    write_manifest(sandbox, [good_entry(sandbox, "D00_pipeline_overview"), good_entry(sandbox, "D01_phase1_lens_gyro", status="stub")])
    out, errors = A.resolve_inserts(plan, frozen[0], require_tier="none", allow_stubs=False)
    assert errors == []
    st = {r.id: r.status for rows in out.values() for r in rows}
    assert st["D00_pipeline_overview"] == "real" and st["D01_phase1_lens_gyro"] == "absent"


def test_allow_stubs_fills_every_gap(sandbox, plan, frozen):
    write_manifest(sandbox, [good_entry(sandbox, "D00_pipeline_overview")])
    out, errors = A.resolve_inserts(plan, frozen[0], require_tier="P0", allow_stubs=True)
    assert errors == []
    st = [r.status for rows in out.values() for r in rows]
    assert st.count("real") == 1 and st.count("stub") == 26


def test_wrong_size_and_audio_are_rejected(sandbox, plan, frozen):
    f = sandbox / "inserts" / "out"
    f.mkdir(parents=True)
    make_clip(f / "small.mp4", 1.0, 640, 360)
    make_clip(f / "loud.mp4", 1.0, audio=True)
    entries = [{**good_entry(sandbox, "D00_pipeline_overview"), "file": "small.mp4", "sha256": hashlib.sha256((f / "small.mp4").read_bytes()).hexdigest()},
               {**good_entry(sandbox, "D01_phase1_lens_gyro"), "file": "loud.mp4", "sha256": hashlib.sha256((f / "loud.mp4").read_bytes()).hexdigest()}]
    write_manifest(sandbox, entries)
    _, errors = A.resolve_inserts(plan, frozen[0], require_tier="P0", allow_stubs=False)
    assert any("1280x720" in e for e in errors) and any("audio" in e for e in errors)


def test_real_insert_without_provenance_is_rejected(sandbox, plan, frozen):
    write_manifest(sandbox, [good_entry(sandbox, "R02_raw_dual_fisheye", kind="real", provenance=[])])
    _, errors = A.resolve_inserts(plan, frozen[0], require_tier="P0", allow_stubs=False)
    assert any("provenance" in e for e in errors)
