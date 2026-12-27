"""Frozen v1 timeline (plan section 4.2): recompute from narration WAVs, assert, build the 16 kHz voice stem."""
import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

P = Path(__file__).resolve().parents[1]
X = P.parent
NARR = X / "narration"
FPS = 30
XF = 0.5
TOTAL_FRAMES = 5608
TOTAL_SEC = 186.9332

# id: (start, dur, lead, voice, tail, voice_start, voice_end, sha256 prefix)  -- plan section 4.2
FROZEN = {
    "scene_01": (0.0000, 19.3000, 1.2, 17.002, 1.1, 1.200, 18.202, "ce280d2e472c"),
    "scene_02": (18.8000, 18.2333, 0.6, 16.530, 1.1, 19.400, 35.930, "4b697bc35cad"),
    "scene_03": (36.5333, 18.7333, 0.6, 17.044, 1.1, 37.133, 54.177, "86a1181ae77c"),
    "scene_04": (54.7666, 17.1000, 0.6, 15.388, 1.1, 55.367, 70.755, "c33ca65e93f8"),
    "scene_05": (71.3666, 19.9333, 0.6, 18.239, 1.1, 71.967, 90.206, "e42e39522709"),
    "scene_06": (90.7999, 19.0000, 0.6, 17.287, 1.1, 91.400, 108.687, "1bd9a74f772e"),
    "scene_07": (109.2999, 17.7000, 0.6, 15.999, 1.1, 109.900, 125.899, "40da9c83c371"),
    "scene_08": (126.4999, 23.4000, 0.6, 21.704, 1.1, 127.100, 148.804, "b1a99f528818"),
    "scene_09": (149.3999, 15.6333, 0.6, 13.946, 1.1, 150.000, 163.946, "c82b13d3ea2a"),
    "scene_10": (164.5332, 22.4000, 0.6, 18.815, 3.0, 165.133, 183.948, "33b255d16a27"),
}
LEADS = {k: v[2] for k, v in FROZEN.items()}
TAILS = {k: v[4] for k, v in FROZEN.items()}


def read_bgr(path, w=None, h=None):
    """Decode a BT.709/tv video to BGR frames with ffmpeg using the correct matrix (OpenCV would assume BT.601)."""
    import subprocess
    if w is None:
        out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                                       "-of", "csv=p=0", str(path)]).decode().strip().split(",")
        w, h = int(out[0]), int(out[1])
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vf", "scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int+bicubic,format=bgr24",
           "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    n = len(raw) // (w * h * 3)
    return list(np.frombuffer(raw, np.uint8).reshape(n, h, w, 3))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def compute():
    """Recompute timeline from the WAVs; assert it equals the frozen table to within one frame."""
    rows, cursor, shas, wavs = [], 0.0, {}, {}
    for sid, fr in FROZEN.items():
        wav = NARR / f"{sid.replace('scene_', 'scene_')}.wav"
        info = sf.info(str(wav))
        voice = round(info.frames / info.samplerate, 3)  # v1 stores vo["dur"] at 3 decimals
        lead, tail = LEADS[sid], TAILS[sid]
        dur = round(round((lead + voice + tail) * FPS) / FPS, 4)
        start = round(cursor, 4)
        cursor += dur - XF
        digest = sha256_file(wav)
        assert digest.startswith(fr[7]), f"{sid}: narration sha {digest[:12]} != frozen {fr[7]}"
        for name, got, want in (("start", start, fr[0]), ("dur", dur, fr[1]), ("voice", voice, fr[3]),
                                ("voice_start", start + lead, fr[5]), ("voice_end", start + lead + voice, fr[6])):
            assert abs(got - want) <= 1 / FPS + 1e-6, f"{sid}: {name} {got} vs frozen {want}"
        rows.append(dict(id=sid, start=start, dur=dur, lead=lead, voice=voice, voice_start=start + lead, wav=str(wav)))
        shas[sid] = digest
    total = round(cursor + XF, 4)
    assert abs(total - TOTAL_SEC) <= 1 / FPS + 1e-6, f"total {total} vs {TOTAL_SEC}"
    assert int(round(total * FPS)) == TOTAL_FRAMES, (total, TOTAL_FRAMES)
    lines = [f"{r['id']} {r['start']:.4f} {r['dur']:.4f} {r['lead']:.4f} {r['voice']:.4f}" for r in rows]
    tl_sha = hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()
    return rows, total, shas, lines, tl_sha


def build_stem(rows, total, out: Path, sr=16000):
    n = int(round(total * sr))
    stem = np.zeros(n, np.float32)
    for r in rows:
        x, fs = sf.read(r["wav"], dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(1)
        assert fs == 24000, fs
        y = resample_poly(x, 2, 3).astype(np.float32)
        a = int(round(r["voice_start"] * sr))
        stem[a:a + len(y)] += y[: max(0, n - a)]
    sf.write(str(out), stem, sr, subtype="PCM_16")
    return stem


if __name__ == "__main__":
    rows, total, shas, lines, tl_sha = compute()
    print("\n".join(lines)); print("total", total, "frames", int(round(total * FPS)), "timeline_sha256", tl_sha)
    stem = build_stem(rows, total, P / "work" / "voice_timeline_16k.wav")
    print("stem", len(stem) / 16000, "s peak", float(np.abs(stem).max()), "rms", float(np.sqrt((stem ** 2).mean())))
