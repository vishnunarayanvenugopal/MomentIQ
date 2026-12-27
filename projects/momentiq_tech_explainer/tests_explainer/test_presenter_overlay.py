import subprocess

import numpy as np
import pytest

import assemble_explainer as A


def run_overlay(tmp_path, plan, frozen, layer, seconds=3.0):
    stem = tmp_path / "stem.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"sine=f=220:d={seconds}", "-ar", "48000", str(stem)], check=True)
    args, graph, label = A.presenter_overlay(plan, layer, frozen[0], seconds, stem, 1, "base")
    out = tmp_path / "ov.mp4"
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c=0x05070D:s=1920x1080:r=30:d={seconds}",
           *map(str, args), "-filter_complex", ";".join(["[0:v]format=yuv420p[base]", *graph]), "-map", f"[{label}]", "-t", str(seconds),
           "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0", "-pix_fmt", "yuv444p", str(out)]
    subprocess.run(cmd, check=True)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 1080, 1920, 3)


def bright_clip(path, seconds):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=c=0xC8A070:s=380x380:r=30:d={seconds}", "-pix_fmt", "yuv420p",
                    "-c:v", "libx264", "-preset", "ultrafast", str(path)], check=True)
    return path


@pytest.mark.parametrize("mode", ["lipsync", "still"])
def test_presenter_is_a_masked_circle_at_hero_geometry(tmp_path, plan, frozen, mode):
    src = bright_clip(tmp_path / "p.mp4", 3.0)
    if mode == "still":
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-frames:v", "1", str(tmp_path / "poster.png")], check=True)
        src = tmp_path / "poster.png"
    layer = A.PresenterLayer(mode, src, 380, {"cx": 190, "cy": 190, "r": 182, "feather_px": 2})
    f = run_overlay(tmp_path, plan, frozen, layer)
    assert len(f) == 90
    frame = f[60]                                                    # t = 2.0 s: scene 01 hero, 440 px at (1500, 470)
    cx, cy = 1500, 470
    assert frame[cy, cx].mean() > 100                                # face area carries the clip colour
    assert frame[cy, cx + 195].mean() > 60 or frame[cy, cx + 215].mean() > 60   # accent ring just outside the 220 px radius
    corner = frame[cy - 205, cx - 205]                               # square-crop corner is outside the circle: background only
    assert corner.mean() < 40
    assert f[3][cy, cx].mean() < 20                                  # not yet faded in at 0.1 s
    assert frame[:, :1200].mean() < 12                               # nothing leaks onto the left half of the frame


def test_presenter_fades_out_before_end(tmp_path, plan, frozen):
    layer = A.PresenterLayer("lipsync", bright_clip(tmp_path / "p.mp4", 3.0), 380, {"cx": 190, "cy": 190, "r": 182, "feather_px": 2})
    f = run_overlay(tmp_path, plan, frozen, layer, seconds=3.0)
    assert f[-2][470, 1500].mean() < 30                              # fade-out finished (last 1.2 s window, 0.6 s fade)
