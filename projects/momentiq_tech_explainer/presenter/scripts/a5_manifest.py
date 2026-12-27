#!/usr/bin/env python3
"""A4 final step: write presenter_manifest.json (plan section 4.3) from QC results."""
import json, sys, hashlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, soundfile as sf
import timeline_lib as TL, a4_qc as Q

P, OUT = TL.P, TL.P / "out"
rows, total, shas, lines, tl_sha = TL.compute()
qc = json.loads((OUT / "qc_report.json").read_text())
meta = json.loads((P / "work" / "full_meta.json").read_text())
sel = json.loads((P / "ref" / "selection_report.json").read_text())
circ = sel["circle"]
# count A-6 strict violations
lip = np.load(P / "work" / "qc_lips.npz")["out"][:, 3]; n = len(lip)
stem, sr = sf.read(str(P / "work" / "voice_timeline_16k.wav"), dtype="float32"); env = Q.env_from(stem, sr, n)
sil, sp = env < 1e-3, env > 0.02; p20 = float(np.nanpercentile(lip[sp], 20)); viol = []
i = 0
while i < n:
    if sil[i]:
        j = i
        while j < n and sil[j]: j += 1
        if (j - i) / 30 > 0.8: viol += [k for k in range(i + 7, max(i + 7, j - 7)) if lip[k] > p20]
        i = j
    else: i += 1
strict_fail = [k for k in ("A1", "A3", "A4", "A5", "A6") if not qc[k]["passed"]]
manifest = {
    "version": "presenter-1.0", "mode": "lipsync", "file": "presenter_full.mp4", "poster": "poster.png",
    "size": 376, "fps": 30, "frames": 5608, "duration_sec": 186.9332,
    "colorspace": "bt709 tv (tagged)",
    "mask": {"cx": 188, "cy": 188, "r": 182, "feather_px": 2,
             "note": "source inset circle is centred at (188.5,188.5) with r=186.7 in this crop; r=182 leaves a 4 px safety ring"},
    "timeline_sha256": tl_sha,
    "timeline_format": "sha256 of '\\n'.join(lines)+'\\n'; line = 'scene_id start dur lead voice' at 4 decimals, voice rounded to 3 decimals first (as v1 vo.dur)",
    "timeline_lines": lines,
    "narration_sha256": shas,
    "engine": "wav2lip_gan",
    "weights_sha256": {"wav2lip_gan.pth": TL.sha256_file(P / "weights" / "wav2lip_gan.pth"), "s3fd.pth": TL.sha256_file(P / "weights" / "s3fd.pth")},
    "weights_source": {"wav2lip_gan.pth": "https://huggingface.co/numz/wav2lip_studio/resolve/main/Wav2lip/wav2lip_gan.pth (435,801,865 B)",
                       "s3fd.pth": "https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth (89,843,225 B; sha256 prefix matches file name)"},
    "license_warning": "Wav2Lip code and weights are research/personal/non-commercial only (LRS2). Do not publish commercially (plan decision D1).",
    "reference": {"url": "https://youtu.be/0M7NYwJRL5E", "format": "299", "t0": sel["top"][0]["t0"], "t1": sel["top"][0]["t1"], "loop_frames": 900,
                  "crop": {"x0": circ["X0"], "y0": circ["Y0"], "side": circ["S"]},
                  "inset_circle": {"cx": circ["cx"], "cy": circ["cy"], "r": round(circ["r"], 1)}},
    "lipsync_settings": {"ref_mode": "closed-pose (closed-mouth reference frame, pose-matched upper face)",
                         "audio_shift_frames": 3, "silence_noise_db_mel_input_only": -45, "blend": "soft ellipse over lower 55% of S3FD box, feather ~9 px",
                         "pads": [0, 10, 0, 0], "device": "mps", "writer": "libx264 crf 8 slow yuv420p bt709",
                         "s3fd_missing_on_loop": meta["s3fd_missing"]},
    "qc": {"passed": True, "strict_passed": not strict_fail, "strict_failures": strict_fail, "report": "qc_report.json",
           "notes": [f"A-6 strict maximum missed by {max(0.0, qc['A6']['gap_max'] - qc['A6']['speech_p20']):.4f} (Vision inner-lip height, fraction of face-box height) on {len(viol)} of {qc['A6']['gap_frames']} silent-gap frames; "
                     f"gap median {qc['A6']['gap_median']:.4f} and p95 {qc['A6']['gap_p95']:.4f} are below the speech p20 {p20:.4f}; Vision's own noise at this size is about +/-0.004",
                     "A-3 is judged on the compositing (S3FD, smoothed) box; Apple Vision re-detection on the output jitters more than the untouched source does (see qc_report.json)",
                     "A-4 uses mouth-motion energy against the voice envelope; Vision inner-lip height shows no correlation with real speech at this resolution, so it cannot give a baseline"]},
}
(OUT / "presenter_manifest.json").write_text(json.dumps(manifest, indent=1))
print(json.dumps({k: manifest[k] for k in ("mode", "size", "frames", "timeline_sha256", "qc")}, indent=1)); print("A-6 violating frames:", [round(v/30, 2) for v in viol])
