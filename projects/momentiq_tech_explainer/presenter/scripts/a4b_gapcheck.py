"""Quick A-6 probe: Vision inner-lip opening on silent-gap frames vs every 4th speech frame of a candidate render."""
import sys, subprocess, numpy as np, soundfile as sf
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a4_qc as Q, timeline_lib as TL
import Vision, Foundation
vid = sys.argv[1]
fr = TL.read_bgr(vid); n = len(fr)
stem, sr = sf.read(str(TL.P / "work" / "voice_timeline_16k.wav"), dtype="float32"); env = Q.env_from(stem, sr, n)
sil = env < 1e-3; sp = env > 0.02
gap = np.zeros(n, bool); i = 0
while i < n:
    if sil[i]:
        j = i
        while j < n and sil[j]: j += 1
        if (j - i) / 30 > 0.8: gap[i + 7:max(i + 7, j - 7)] = True
        i = j
    else: i += 1
idx_g = np.where(gap)[0]; idx_s = np.where(sp)[0][::4]
def lipof(i):
    r = Q.vision(fr[i], Vision, Foundation); return np.nan if r is None else r[3]
g = np.array([lipof(i) for i in idx_g]); s = np.array([lipof(i) for i in idx_s])
p20 = np.nanpercentile(s, 20)
print(f"speech p50 {np.nanpercentile(s,50):.4f} p80 {np.nanpercentile(s,80):.4f} p95 {np.nanpercentile(s,95):.4f}"); print(f"{vid}: speech p20 {p20:.4f} | gap median {np.nanmedian(g):.4f} p95 {np.nanpercentile(g,95):.4f} max {np.nanmax(g):.4f} | frac gap>p20 {np.mean(g>p20):.2f}")
