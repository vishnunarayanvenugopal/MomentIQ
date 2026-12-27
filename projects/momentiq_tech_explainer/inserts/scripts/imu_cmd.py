"""Subprocess helper: write a roll sendcmd for a window of an .lrv using the pipeline's own imu_gyro module.

usage: PYTHONPATH=<repo>/src python imu_cmd.py <lrv> <out.cmd> <start_sec> <dur_sec> [roll_sign]
Only writes the one file given as <out.cmd> (inside inserts/work/).
"""
import json
import sys

from vidx.m01_reframe.imu_gyro import compute_roll_series, format_roll_sendcmd, has_imu, read_imu_samples

lrv, out, start, dur = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
sign = float(sys.argv[5]) if len(sys.argv) > 5 else -1.0  # configs/reframe_presets.yaml gyro_roll.roll_sign
axis = sys.argv[6] if len(sys.argv) > 6 else "roll"  # roll (pipeline default) | pitch (lateral-axis variant, see build_real.py R03b)
step = float(sys.argv[7]) if len(sys.argv) > 7 else 0.5
ok = has_imu(lrv)
res = {"has_imu": bool(ok)}
if ok:
    t, a, _g = read_imu_samples(lrv)
    series = compute_roll_series(t, a, step_sec=step, duration_sec=float(t[-1]))
    txt = format_roll_sendcmd(series, roll_sign=sign, start_sec=start, duration_sec=dur)
    if axis == "pitch":
        txt = txt.replace(" roll ", " pitch ")
    open(out, "w").write(txt)
    res["series"] = [[round(tt, 3), round(r, 3)] for tt, r in series if start - 1e-9 <= tt <= start + dur + 1e-9]
    rolls = [r for tt, r in series if start <= tt <= start + dur]
    res.update(n_keyframes=len(txt.splitlines()), roll_window_deg=[round(min(rolls), 2), round(max(rolls), 2)], samples=int(len(t)))
print(json.dumps(res))
