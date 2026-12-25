"""v0.9.0 Phase 1B: canonical 360 lens order, VideoToolbox decode, IMU `0x0300` gyro roll, 4-direction index pass.

Tests that need real Insta360 masters skip cleanly when `~/Desktop/DCIM` is absent.
"""

from __future__ import annotations

import math
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from vidx.core.schemas import ProjectionType, ReframeKeyframe
from vidx.m01_reframe import reframe as rf
from vidx.m01_reframe.imu_gyro import (
    accel_to_roll_deg,
    compute_roll_series,
    decode_imu_record,
    format_roll_sendcmd,
    has_imu,
    read_imu_samples,
    write_gyro_roll_sendcmd,
    write_v360_pan_sendcmd,
)
from vidx.m03_intel import asr_local

DCIM = Path.home() / "Desktop" / "DCIM"
CALIBRATION_CLIPS = ["036", "089", "065"]


def _find_pair(num: str) -> tuple[Path, Path] | None:
    if not DCIM.exists():
        return None
    insv = next(DCIM.rglob(f"VID_*_00_{num}.insv"), None)
    lrv = next(DCIM.rglob(f"LRV_*_01_{num}.lrv"), None)
    return (insv, lrv) if insv and lrv else None


requires_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


# ------------------------------------------------------------------------------------------------
# 1. Lens order
# ------------------------------------------------------------------------------------------------
def test_insv_canonical_hstack_is_stream1_then_stream0():
    pre, v360_in = rf._v360_input_prefix(ProjectionType.DFISHEYE_DUAL_STREAM, 193.0, 193.0)
    assert pre == "[0:v:1][0:v:0]hstack[in360];[in360]"
    assert "[0:v:0][0:v:1]hstack" not in pre
    assert v360_in == "input=dfisheye:ih_fov=193.0:iv_fov=193.0"


def test_lrv_single_stream_and_equirect_unchanged():
    pre, v = rf._v360_input_prefix(ProjectionType.DFISHEYE_SINGLE_STREAM, 193.0, 193.0)
    assert (pre, v) == ("[0:v:0]", "input=dfisheye:ih_fov=193.0:iv_fov=193.0")
    equi = next((m for m in ProjectionType if "EQUI" in m.name), None)
    if equi is not None:
        assert rf._v360_input_prefix(equi, 193.0, 193.0) == ("[0:v:0]", "input=e")


@pytest.mark.skipif(not DCIM.exists(), reason="Desktop/DCIM not present")
@requires_ffmpeg
@pytest.mark.parametrize("num", CALIBRATION_CLIPS)
def test_insv_lrv_lens_alignment_ncc_on_local_dcim(num):
    pair = _find_pair(num)
    if pair is None:
        pytest.skip(f"clip #{num} pair not in DCIM")
    res = rf.verify_insv_lrv_lens_alignment(*pair)
    assert res["ncc_yaw0"] >= 0.90, res
    assert res["ncc_yaw0"] > res["ncc_yaw180"], res
    assert res["aligned"] is True
    # Evidence that the pre-v0.9 order really was the opposite hemisphere
    assert res["ncc_legacy_order_yaw0"] < res["ncc_yaw0"]


# ------------------------------------------------------------------------------------------------
# 2. Hardware decode, presets
# ------------------------------------------------------------------------------------------------
def test_hwaccel_precedes_input_and_falls_back_to_software(monkeypatch):
    calls: list[list[str]] = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        rc = 1 if "-hwaccel" in cmd else 0  # VideoToolbox refuses -> software must succeed
        return subprocess.CompletedProcess(cmd, rc, "", "videotoolbox failed")

    monkeypatch.setattr(rf.subprocess, "run", fake_run)
    res = rf._run_ffmpeg_hwaccel_fallback(lambda hw: ["ffmpeg", "-y", *hw, "-ss", "1", "-i", "x.insv", "out.jpg"])
    assert res.returncode == 0
    assert len(calls) == 2
    first, second = calls
    assert first.index("-hwaccel") < first.index("-i") and first[first.index("-hwaccel") + 1] == "videotoolbox"
    assert "-hwaccel" not in second


def test_hwaccel_disabled_runs_once_in_software(monkeypatch):
    calls: list[list[str]] = []
    monkeypatch.setattr(
        rf.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", "")
    )
    rf._run_ffmpeg_hwaccel_fallback(lambda hw: ["ffmpeg", *hw, "-i", "a"], use_hwaccel=False)
    assert len(calls) == 1 and "-hwaccel" not in calls[0]


def test_compass_probe_uses_hwaccel_before_input(monkeypatch, tmp_path):
    seen: list[list[str]] = []

    def fake_run(cmd, **kw):
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 1, "", "stop")

    monkeypatch.setattr(rf.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError):
        rf.probe_compass_window(tmp_path / "a.insv", ProjectionType.DFISHEYE_DUAL_STREAM, 1.0, [{"yaw": 0.0}], 193.0, 193.0)
    assert "-hwaccel" in seen[0] and seen[0].index("-hwaccel") < seen[0].index("-i")
    assert "[0:v:1][0:v:0]hstack" in " ".join(seen[0])
    assert "-hwaccel" not in seen[1]


def test_presets_are_1080p_x5_calibrated_and_heuristic():
    cfg = rf.load_reframe_presets()
    assert (cfg["aspects"]["16:9"]["width"], cfg["aspects"]["16:9"]["height"]) == (1920, 1080)
    assert cfg["default_ih_fov"] == 193.0 and cfg["default_iv_fov"] == 193.0
    assert cfg["selection"]["selector_backend"] == "heuristic"
    assert cfg["gyro_roll"]["enabled"] is True
    assert yaml.safe_load(rf.DEFAULT_PRESET_PATH.read_text())["hwaccel"] == "videotoolbox"


def test_ff_escape_path_protects_special_characters():
    q = rf._ff_escape_path("/tmp/a b,c:d/g.cmd")
    assert q.startswith("'") and q.endswith("'") and "\\:" in q and "," in q


# ------------------------------------------------------------------------------------------------
# 3. IMU decode / roll / sendcmd
# ------------------------------------------------------------------------------------------------
def _compact_record(roll_deg: float, n: int = 2000, base_t_us: int = 5_000_000, noise: float = 0.0) -> bytes:
    """X-series layout: u64 us + 6 x u16 (offset 32768). Gravity ~1020 LSB along axis0 (negative), tilt into axis1."""
    rng = np.random.default_rng(0)
    out = bytearray()
    for i in range(n):
        ax = -1020.0 * math.cos(math.radians(roll_deg))
        ay = -1020.0 * math.sin(math.radians(roll_deg))
        vals = [ax, ay, 0.0, 0.0, 0.0, 0.0]
        vals = [v + rng.normal(0, noise) for v in vals]
        out += struct.pack("<Q6H", base_t_us + i * 1000, *[int(round(v + 32768)) for v in vals])
    return bytes(out)


def _legacy_record(n: int = 400) -> bytes:
    out = bytearray()
    for i in range(n):
        out += struct.pack("<Q6d", i * 1000, -9.7, -1.4, 0.2, 0.0, 0.01, 0.0)
    return bytes(out)


def test_decode_compact_20_byte_record():
    t, accel, gyro = decode_imu_record(_compact_record(10.0))
    assert accel.shape == (2000, 3) and gyro.shape == (2000, 3)
    assert t[0] == 0.0 and t[-1] == pytest.approx(1.999, abs=1e-6)  # 1 kHz microsecond stamps -> seconds
    assert accel[:, 0].mean() < -900


def test_decode_legacy_56_byte_record():
    t, accel, gyro = decode_imu_record(_legacy_record())
    assert accel.shape == (400, 3)
    assert accel[0, 0] == pytest.approx(-9.7)
    assert t[-1] == pytest.approx(0.399)


def test_decode_rejects_garbage():
    assert decode_imu_record(b"\x00" * 7) is None
    assert decode_imu_record(np.random.default_rng(1).bytes(2000)) is None


def test_roll_magnitude_tracks_tilt_and_is_clamped():
    t, accel, _ = decode_imu_record(_compact_record(12.0))
    series = compute_roll_series(t, accel, step_sec=0.5)
    assert abs(abs(np.mean([r for _, r in series])) - 12.0) < 0.5
    assert [round(x, 3) for x, _ in series[:3]] == [0.0, 0.5, 1.0]
    t2, accel2, _ = decode_imu_record(_compact_record(70.0))
    assert max(abs(r) for _, r in compute_roll_series(t2, accel2)) <= 45.0
    # axis-agnostic: upright camera => 0 deg
    assert abs(accel_to_roll_deg(np.array([[-1000.0, 0.0, 0.0]] * 5))).max() < 1e-6


def test_sendcmd_format_clamp_sign_and_rebase():
    series = [(0.0, 3.0), (0.5, 50.0), (1.0, -60.0), (1.5, 1.234)]
    text = format_roll_sendcmd(series, roll_sign=-1.0)
    lines = text.strip().splitlines()
    assert lines[0] == "0.000 v360@lvl roll -3.00;"
    assert lines[1] == "0.500 v360@lvl roll -45.00;"  # clamped to [-45, +45]
    assert lines[2] == "1.000 v360@lvl roll 45.00;"
    assert lines[3] == "1.500 v360@lvl roll -1.23;"
    # clip cut with -ss 1.0 re-bases graph time to 0 and seeds t=0 with the last earlier value
    rebased = format_roll_sendcmd(series, start_sec=1.0).strip().splitlines()
    assert rebased[0].startswith("0.000 v360@lvl roll")
    assert rebased[1] == "0.500 v360@lvl roll 1.23;"


def test_write_gyro_roll_uses_imu_when_present(tmp_path, monkeypatch):
    fake = (np.arange(0, 3, 0.001), np.tile([-1000.0, -150.0, 0.0], (3000, 1)), np.zeros((3000, 3)))
    monkeypatch.setattr("vidx.m01_reframe.imu_gyro.read_imu_samples", lambda p: fake)
    meta = write_gyro_roll_sendcmd(tmp_path / "x.insv", tmp_path / "g.cmd", duration_sec=3.0, roll_sign=-1.0)
    assert meta["source"] == "imu"
    first = (tmp_path / "g.cmd").read_text().splitlines()[0]
    assert first.startswith("0.000 v360@lvl roll -8.") or first.startswith("0.000 v360@lvl roll -9.")


def test_no_imu_falls_back_to_horizon_estimate_then_level(tmp_path):
    plain = tmp_path / "no_trailer.mp4"
    plain.write_bytes(b"\x00" * 4096)
    calls = []

    def fallback(src, dur, step):
        calls.append((src, dur, step))
        return [(0.0, 2.0), (0.5, 4.0)]

    meta = write_gyro_roll_sendcmd(plain, tmp_path / "a.cmd", duration_sec=1.0, fallback_roll_fn=fallback, roll_sign=1.0)
    assert meta["source"] == "horizon_estimate" and calls
    assert (tmp_path / "a.cmd").read_text().splitlines()[1] == "0.500 v360@lvl roll 4.00;"
    lvl = write_gyro_roll_sendcmd(plain, tmp_path / "b.cmd", duration_sec=1.0)
    assert lvl["source"] == "level"
    assert set(l.split()[-1] for l in (tmp_path / "b.cmd").read_text().splitlines()) == {"0.00;"}


def test_estimate_horizon_roll_deg_is_wired_into_fallback(tmp_path, monkeypatch):
    """`estimate_horizon_roll_deg` (reframe.py) must actually be called for IMU-less clips."""
    import cv2

    img = np.zeros((360, 640, 3), np.uint8)
    cv2.line(img, (0, 200), (639, 200 + int(639 * math.tan(math.radians(6)))), (255, 255, 255), 3)
    cv2.imwrite(str(tmp_path / "h_0001.jpg"), img)
    seen = []
    real = rf.estimate_horizon_roll_deg
    monkeypatch.setattr(rf, "estimate_horizon_roll_deg", lambda f: seen.append(1) or real(f))

    class _R:
        returncode = 0

    def fake_hw(build_cmd, **kw):
        out = Path(build_cmd([])[-1])
        shutil.copy(tmp_path / "h_0001.jpg", out.parent / "h_0001.jpg")
        return _R()

    monkeypatch.setattr(rf, "_run_ffmpeg_hwaccel_fallback", fake_hw)
    series = rf.estimate_horizon_roll_series(
        tmp_path / "n.mp4", 2.0, 0.5, projection=ProjectionType.DFISHEYE_SINGLE_STREAM
    )
    assert seen, "estimate_horizon_roll_deg was not called"
    assert series and all(abs(v) <= 20.0 for _, v in series)
    assert series[0][1] == pytest.approx(-6.0, abs=1.5)  # sign-normalized to IMU convention


def test_pan_keyframes_are_eased_and_take_shortest_yaw_arc(tmp_path):
    kfs = [ReframeKeyframe(t=0.0, yaw=170.0, pitch=0.0), ReframeKeyframe(t=1.0, yaw=-170.0, pitch=10.0)]
    path = write_v360_pan_sendcmd(kfs, tmp_path / "p.cmd", step_sec=0.1)
    lines = path.read_text().strip().splitlines()
    assert len(lines) == 11
    assert lines[0].startswith("0.000 v360@lvl yaw 170.000, v360@lvl pitch 0.000, v360@lvl roll 0.000;")
    yaws = [float(l.split("yaw ")[1].split(",")[0]) for l in lines]
    # shortest arc crosses +-180 instead of sweeping through 0
    assert all(abs(y) > 169.0 for y in yaws)
    assert yaws[-1] == pytest.approx(-170.0)
    pitches = [float(l.split("pitch ")[1].split(",")[0]) for l in lines]
    steps = np.diff(pitches)
    assert steps[0] < steps[4] and steps[-1] < steps[5]  # smoothstep: slow-in / slow-out
    # dict keyframes + roll override
    p2 = write_v360_pan_sendcmd([{"t": 0, "yaw": 0}, {"t": 0.3, "yaw": 30}], tmp_path / "q.cmd", 0.1, roll_fn=lambda t: 99.0)
    assert "roll 45.000;" in p2.read_text()


@pytest.mark.skipif(not DCIM.exists(), reason="Desktop/DCIM not present")
@pytest.mark.parametrize("num", CALIBRATION_CLIPS)
def test_real_insv_0x0300_imu_decodes_to_plausible_gravity(num):
    pair = _find_pair(num)
    if pair is None:
        pytest.skip(f"clip #{num} not in DCIM")
    insv, _ = pair
    assert has_imu(insv)
    decoded = read_imu_samples(insv)
    assert decoded is not None
    t, accel, gyro = decoded
    assert t[-1] > 5.0 and np.median(np.diff(t)) == pytest.approx(0.001, rel=0.05)  # 1 kHz
    # Vibration rectifies instantaneous |a| on a moving bike, but the clip-mean vector cancels it -> ~1 g (~1020 LSB)
    assert 800.0 < np.linalg.norm(accel.mean(axis=0)) < 1250.0
    assert np.argmax(np.abs(accel.mean(axis=0))) == 0  # X-series: axis 0 is the camera's vertical axis when upright
    series = compute_roll_series(t, accel)
    assert series and all(-45.0 <= r <= 45.0 for _, r in series)


@pytest.mark.skipif(not DCIM.exists(), reason="Desktop/DCIM not present")
def test_clip_070_has_no_imu_and_uses_fallback(tmp_path):
    insv = next(DCIM.rglob("VID_*_00_070.insv"), None)
    if insv is None:
        pytest.skip("#070 not in DCIM")
    assert not has_imu(insv)
    assert read_imu_samples(insv) is None
    meta = write_gyro_roll_sendcmd(insv, tmp_path / "g.cmd", duration_sec=2.0, fallback_roll_fn=lambda *a: [(0.0, 1.0)])
    assert meta["source"] == "horizon_estimate"


# ------------------------------------------------------------------------------------------------
# 4. 4-direction index pass + FLAC (synthetic + real)
# ------------------------------------------------------------------------------------------------
def _synthetic_single_stream_lrv(path: Path, dur: int = 3) -> None:
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", f"testsrc2=duration={dur}:size=1664x832:rate=25",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={dur}:sample_rate=44100",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path),
        ],
        check=True,
    )


@requires_ffmpeg
def test_extract_4dir_index_frames_and_flac_synthetic(tmp_path):
    src = tmp_path / "syn.mp4"
    _synthetic_single_stream_lrv(src)
    cmd = tmp_path / "g.cmd"
    cmd.write_text("0.000 v360@lvl roll 0.00;\n1.000 v360@lvl roll 5.00;\n2.000 v360@lvl roll -5.00;\n")
    out = rf.extract_4dir_index_frames_and_flac(
        src, tmp_path / "frames", tmp_path / "a.flac", gyro_cmd_path=cmd, duration_sec=3.0
    )
    assert set(out["frames"]) == {0.0, 90.0, 180.0, 270.0}
    assert out["n_frames_per_dir"] == 2  # fps=0.5 over 3 s -> t=0, 2
    import cv2

    img = cv2.imread(str(out["frames"][90.0][0]))
    assert img.shape[:2] == (360, 640)
    assert out["flac"] and out["flac"].stat().st_size > 1000
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,sample_rate", "-of", "csv=p=0", str(out["flac"])],
        capture_output=True, text=True,
    ).stdout
    assert "flac" in probe and "48000" in probe


@pytest.mark.skipif(not DCIM.exists(), reason="Desktop/DCIM not present")
@requires_ffmpeg
def test_extract_4dir_index_on_real_insv_3s_with_imu_gyro(tmp_path):
    pair = _find_pair("036")
    if pair is None:
        pytest.skip("#036 not in DCIM")
    insv, _ = pair
    cmd = tmp_path / "gyro_roll.cmd"
    meta = write_gyro_roll_sendcmd(insv, cmd, duration_sec=3.0, roll_sign=-1.0)
    assert meta["source"] == "imu" and meta["n_keyframes"] >= 6
    out = rf.extract_4dir_index_frames_and_flac(insv, tmp_path / "fr", tmp_path / "a.flac", gyro_cmd_path=cmd, duration_sec=3.0)
    assert out["projection"] == ProjectionType.DFISHEYE_DUAL_STREAM.value
    assert out["n_frames_per_dir"] >= 2 and out["flac"] is not None
    import cv2

    # front (yaw 0) and rear (yaw 180) hemispheres must be visibly different images
    a = cv2.imread(str(out["frames"][0.0][0]), cv2.IMREAD_GRAYSCALE).astype(float)
    b = cv2.imread(str(out["frames"][180.0][0]), cv2.IMREAD_GRAYSCALE).astype(float)
    assert np.abs(a - b).mean() > 10.0


@pytest.mark.skipif(not DCIM.exists(), reason="Desktop/DCIM not present")
@requires_ffmpeg
def test_extract_flat_clip_1080p_with_gyro_roll_on_real_insv(tmp_path):
    pair = _find_pair("089")
    if pair is None:
        pytest.skip("#089 not in DCIM")
    insv, _ = pair
    recipe = rf.ReframeRecipe(
        mode="locked_angle", ih_fov=193.0, iv_fov=193.0, h_fov=82.0, v_fov=52.0, horizon_lock=True,
        keyframes=[ReframeKeyframe(t=0.0, yaw=0.0, pitch=0.0, roll=0.0)],
    )
    out = tmp_path / "flat.mp4"
    rf._extract_flat_clip(
        insv, out, ProjectionType.DFISHEYE_DUAL_STREAM, 4.0, 6.0, recipe, 1920, 1080, has_audio=True,
        gyro_cfg=rf.load_reframe_presets()["gyro_roll"],
    )
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(out)],
        capture_output=True, text=True,
    ).stdout.strip()
    assert probe == "1920,1080"


# ------------------------------------------------------------------------------------------------
# 5. ASR default model
# ------------------------------------------------------------------------------------------------
def test_asr_default_is_large_v3_turbo_with_small_fallback(monkeypatch, tmp_path):
    import inspect

    sig = inspect.signature(asr_local.transcribe_clip_conversations)
    assert sig.parameters["model_repo"].default == "mlx-community/whisper-large-v3-turbo"
    assert asr_local.FALLBACK_ASR_MODEL_REPO == "mlx-community/whisper-small-mlx"

    used: list[str] = []

    class _FakeWhisper:
        @staticmethod
        def transcribe(path, path_or_hf_repo, **kw):
            used.append(path_or_hf_repo)
            if path_or_hf_repo.endswith("large-v3-turbo"):
                raise RuntimeError("weights missing")
            return {"segments": [], "language": "en"}

    res, model = asr_local._transcribe_with_model_fallback(
        _FakeWhisper, tmp_path / "x.wav", asr_local.DEFAULT_ASR_MODEL_REPO, word_timestamps=False
    )
    assert model == "mlx-community/whisper-small-mlx"
    assert used == ["mlx-community/whisper-large-v3-turbo", "mlx-community/whisper-small-mlx"]
