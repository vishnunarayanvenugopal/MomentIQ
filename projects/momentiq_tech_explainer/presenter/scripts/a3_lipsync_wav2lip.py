#!/usr/bin/env python3
"""A3: Wav2Lip-GAN lip-sync of a ping-pong looped real clip, driven by the frozen voice stem.

Only vendor `models.Wav2Lip` and the S3FD network/detect helpers are imported (not inference.py / audio.py / api.py).
Checkpoints are loaded with torch.load(weights_only=True).
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

import cv2
import librosa
import numpy as np
import soundfile as sf
import torch
from scipy.signal import lfilter

P = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P / "vendor" / "Wav2Lip"))
from models.wav2lip import Wav2Lip  # noqa: E402
from face_detection.detection.sfd.net_s3fd import s3fd  # noqa: E402
from face_detection.detection.sfd.detect import detect as s3fd_detect  # noqa: E402
from face_detection.detection.sfd.bbox import nms  # noqa: E402

IMG = 96
MEL_STEP = 16


# ---------------------------------------------------------------- audio (Wav2Lip training hparams)
def melspec(wav16k: np.ndarray) -> np.ndarray:
    y = lfilter([1, -0.97], [1], wav16k)                       # pre-emphasis 0.97
    D = librosa.stft(y=y, n_fft=800, hop_length=200, win_length=800)
    basis = librosa.filters.mel(sr=16000, n_fft=800, n_mels=80, fmin=55, fmax=7600)
    S = 20 * np.log10(np.maximum(1e-5, basis @ np.abs(D))) - 20  # ref_level_db 20
    S = np.clip(8 * ((S + 100) / 100) - 4, -4, 4)                # symmetric, min_level_db -100, max_abs 4
    return S.astype(np.float32)                                  # (80, T)


# ---------------------------------------------------------------- face boxes on the loop
def read_frames(path: Path):
    sys.path.insert(0, str(P / "scripts"))
    import timeline_lib as TL
    return [f.copy() for f in TL.read_bgr(path)]   # BT.709 tv -> BGR full range, correct matrix


def load_s3fd(path: Path, device):
    net = s3fd()
    sd = torch.load(str(path), map_location="cpu", weights_only=True)
    net.load_state_dict(sd)
    return net.to(device).eval()


def face_boxes(frames, net, device, cache: Path):
    if cache.exists():
        return np.load(cache)
    raw = []
    t = time.time()
    for i, f in enumerate(frames):
        bl = s3fd_detect(net, f, device)
        keep = nms(bl, 0.3)
        bl = bl[keep, :]
        bl = [b for b in bl if b[-1] > 0.5]
        if not bl:
            raw.append([np.nan] * 4)
        else:
            b = max(bl, key=lambda b: b[-1])
            raw.append([float(b[0]), float(b[1]), float(b[2]), float(b[3])])
        if i % 150 == 0:
            print(f"s3fd {i}/{len(frames)} ({time.time()-t:.0f}s)", flush=True)
    raw = np.array(raw, np.float64)
    np.save(cache, raw)
    return raw


def smooth_boxes(raw, k=5):
    n = len(raw)
    out = raw.copy()
    # fill NaNs by nearest valid (circular)
    bad = np.isnan(raw[:, 0])
    if bad.all():
        raise SystemExit("S3FD found no face at all")
    if bad.any():
        idx = np.where(~bad)[0]
        for i in np.where(bad)[0]:
            j = idx[np.argmin(np.minimum(abs(idx - i), n - abs(idx - i)))]
            out[i] = raw[j]
    pad = k // 2
    ext = np.concatenate([out[-pad:], out, out[:pad]])
    ker = np.ones(k) / k
    sm = np.stack([np.convolve(ext[:, c], ker, mode="valid") for c in range(4)], 1)
    return sm, int(bad.sum())


# ---------------------------------------------------------------- blend mask
def make_mask(w, h, lower_frac=0.55, feather=9):
    """Soft ellipse over the lower `lower_frac` of the box (w x h)."""
    pad = feather * 2
    m = np.zeros((h + 2 * pad, w + 2 * pad), np.float32)
    top = h * (1 - lower_frac)
    cy = pad + top + (h - top) / 2
    cx = pad + w / 2
    cv2.ellipse(m, (int(round(cx)), int(round(cy))), (int(round(w * 0.5)), int(round((h - top) / 2))), 0, 0, 360, 1.0, -1,
                cv2.LINE_AA)
    m = cv2.GaussianBlur(m, (0, 0), feather / 2)
    return m[pad:pad + h, pad:pad + w]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--s3fd", required=True)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--frames", type=int, default=5608)
    ap.add_argument("--start", type=int, default=0, help="first output frame (smoke test)")
    ap.add_argument("--count", type=int, default=0, help="number of frames to render (0 = all)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--pad_bottom", type=int, default=10)
    ap.add_argument("--lower_frac", type=float, default=0.55)
    ap.add_argument("--feather", type=float, default=9)
    ap.add_argument("--ref-mode", choices=["self", "closed", "closed-pose"], default="closed",
                    help="self = reference channel is the frame's own (talking) mouth, as in vendor inference; "
                         "closed = nearest closed-mouth loop frame (stops the real mouth leaking into silence)")
    ap.add_argument("--lip-signal", default=str(P / "work" / "loop_lip.npy"))
    ap.add_argument("--ref-window", type=int, default=24)
    ap.add_argument("--closed-thr", type=float, default=0.0085)
    ap.add_argument("--ref-radius", type=int, default=150)
    ap.add_argument("--crf", type=int, default=12)
    ap.add_argument("--audio-shift-frames", type=float, default=0.0,
                    help="mouth at frame i uses the mel window of frame i-K (compensates Wav2Lip's ~100 ms early mouth)")
    ap.add_argument("--silence-noise-db", type=float, default=None,
                    help="add white noise at this dBFS to the mel input only (digital zero is never seen in training)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta", default=None)
    a = ap.parse_args()
    dev = torch.device(a.device)

    frames = read_frames(Path(a.loop))
    N = len(frames)
    H, W = frames[0].shape[:2]
    print(f"loop {N} frames {W}x{H}", flush=True)

    # S3FD boxes (once on the loop)
    s3 = load_s3fd(Path(a.s3fd), dev)
    raw = face_boxes(frames, s3, a.device, P / "work" / "loop_boxes_raw.npy")
    del s3
    boxes, n_missing = smooth_boxes(raw)
    # padded integer boxes (x1,y1,x2,y2)
    bx = np.zeros((N, 4), int)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        bx[i] = [max(0, int(round(x1))), max(0, int(round(y1))), min(W, int(round(x2))), min(H, int(round(y2 + a.pad_bottom)))]
    print(f"S3FD missing on loop: {n_missing}/{N}; mean box {np.mean(bx[:,2]-bx[:,0]):.1f}x{np.mean(bx[:,3]-bx[:,1]):.1f}", flush=True)
    np.save(P / "work" / "loop_boxes_final.npy", bx)

    # per-loop-frame 96x96 face inputs (BGR) and soft masks
    faces96 = np.stack([cv2.resize(frames[i][bx[i, 1]:bx[i, 3], bx[i, 0]:bx[i, 2]], (IMG, IMG)) for i in range(N)])
    masks = [make_mask(bx[i, 2] - bx[i, 0], bx[i, 3] - bx[i, 1], a.lower_frac, a.feather) for i in range(N)]

    # reference channel: the frame's own crop ("self") or the nearest closed-mouth frame's pixels in this frame's box
    if a.ref_mode == "closed-pose":
        # closed-mouth frames only; among them the one whose UPPER face best matches this frame (pose/expression/lighting),
        # with hysteresis so the reference does not flicker from frame to frame
        lipsig = np.load(a.lip_signal)
        ls = np.convolve(np.pad(lipsig, 2, mode="wrap"), np.ones(5) / 5, mode="valid")
        closed = np.where(ls <= a.closed_thr)[0]
        assert len(closed) > 20, f"only {len(closed)} closed-mouth frames at thr {a.closed_thr}"
        up = faces96[:, : IMG // 2 - 4].astype(np.float32).reshape(N, -1)
        ref_idx = np.zeros(N, int); prev = None; costs = []
        for i in range(N):
            d = np.minimum(np.abs(closed - i), N - np.abs(closed - i))
            cand = closed[d <= a.ref_radius]
            if len(cand) == 0:
                cand = closed[np.argsort(d)[:10]]
            cst = ((up[cand] - up[i]) ** 2).mean(1)
            j = int(np.argmin(cst)); best, bc = cand[j], cst[j]
            if prev is not None and prev in cand:
                pc = cst[int(np.where(cand == prev)[0][0])]
                if pc <= 1.25 * bc:
                    best, bc = prev, pc
            ref_idx[i] = best; prev = best; costs.append(bc)
        refs96 = np.stack([cv2.resize(frames[ref_idx[i]][bx[i, 1]:bx[i, 3], bx[i, 0]:bx[i, 2]], (IMG, IMG)) for i in range(N)])
        sw = int((np.diff(ref_idx) != 0).sum())
        print(f"closed-pose reference: {len(closed)} closed frames, mean upper-face cost {np.mean(costs):.1f}, switches {sw}", flush=True)
        np.save(P / "work" / "ref_idx.npy", ref_idx)
    elif a.ref_mode == "closed":
        lipsig = np.load(a.lip_signal)
        assert len(lipsig) == N, (len(lipsig), N)
        ls = np.convolve(np.pad(lipsig, 2, mode="wrap"), np.ones(5) / 5, mode="valid")
        ref_idx = np.zeros(N, int)
        for i in range(N):
            cand = [(i + d) % N for d in range(-a.ref_window, a.ref_window + 1)]
            ref_idx[i] = cand[int(np.argmin(ls[cand]))]
        refs96 = np.stack([cv2.resize(frames[ref_idx[i]][bx[i, 1]:bx[i, 3], bx[i, 0]:bx[i, 2]], (IMG, IMG)) for i in range(N)])
        print(f"closed-mouth reference: mean lip of chosen refs {ls[ref_idx].mean():.4f} vs loop {ls.mean():.4f}", flush=True)
    else:
        refs96 = faces96

    # audio -> mel
    wav, sr = sf.read(a.audio, dtype="float32")
    assert sr == 16000
    if a.silence_noise_db is not None:
        wav = wav + np.random.default_rng(0).normal(0, 10 ** (a.silence_noise_db / 20), len(wav)).astype(np.float32)
    mel = melspec(wav)
    print("mel", mel.shape, flush=True)
    mult = 80.0 / a.fps

    def mel_chunk(i):
        s = max(0, int((i - a.audio_shift_frames) * mult))
        if s + MEL_STEP > mel.shape[1]:
            return mel[:, mel.shape[1] - MEL_STEP:]
        return mel[:, s:s + MEL_STEP]

    # model
    model = Wav2Lip()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    sd = {k.replace("module.", ""): v for k, v in ck["state_dict"].items()}
    model.load_state_dict(sd)
    model = model.to(dev).eval()

    first = a.start
    last = a.start + (a.count if a.count else a.frames - a.start)
    last = min(last, a.frames)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(a.fps), "-i", "-",
           "-an", "-vf", "scale=in_range=pc:out_range=tv:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int+bicubic,format=yuv420p",
           "-c:v", "libx264", "-crf", str(a.crf), "-preset", "slow", "-pix_fmt", "yuv420p", "-r", str(a.fps),
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", a.out]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    written = 0
    for b0 in range(first, last, a.batch):
        idxs = list(range(b0, min(last, b0 + a.batch)))
        lidx = [i % N for i in idxs]
        img = faces96[lidx].copy()
        masked = img.copy()
        masked[:, IMG // 2:] = 0
        inp = np.concatenate([masked, refs96[lidx]], axis=3).astype(np.float32) / 255.0          # (B,96,96,6)
        mb = np.stack([mel_chunk(i) for i in idxs])[:, None, :, :]                       # (B,1,80,16)
        with torch.no_grad():
            pred = model(torch.from_numpy(mb).to(dev), torch.from_numpy(inp.transpose(0, 3, 1, 2)).to(dev))
        pred = pred.cpu().numpy().transpose(0, 2, 3, 1) * 255.0
        for k, i in enumerate(idxs):
            li = lidx[k]
            x1, y1, x2, y2 = bx[li]
            f = frames[li].copy()
            p = cv2.resize(pred[k].astype(np.float32), (x2 - x1, y2 - y1), interpolation=cv2.INTER_CUBIC)
            m = masks[li][..., None]
            reg = f[y1:y2, x1:x2].astype(np.float32)
            f[y1:y2, x1:x2] = np.clip(reg * (1 - m) + p * m, 0, 255).astype(np.uint8)
            ff.stdin.write(f.tobytes())
            written += 1
        if (b0 - first) // a.batch % 10 == 0:
            el = time.time() - t0
            print(f"frame {idxs[-1]+1}/{last}  {written/max(el,1e-6):.1f} fps  elapsed {el:.0f}s", flush=True)
    ff.stdin.close()
    rc = ff.wait()
    print(f"done: wrote {written} frames in {time.time()-t0:.0f}s, ffmpeg rc={rc}")
    if a.meta:
        Path(a.meta).write_text(json.dumps(dict(loop_frames=N, size=[W, H], s3fd_missing=n_missing, frames=written,
                                                first=first, last=last, ref_mode=a.ref_mode, crf=a.crf, audio_shift_frames=a.audio_shift_frames, silence_noise_db=a.silence_noise_db, mean_box=[float(np.mean(bx[:, 2] - bx[:, 0])), float(np.mean(bx[:, 3] - bx[:, 1]))]), indent=1))
    sys.exit(rc)


if __name__ == "__main__":
    main()
