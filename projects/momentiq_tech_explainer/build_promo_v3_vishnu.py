#!/usr/bin/env python3
"""MomentIQ promo v3, re-voiced with Vishnu's real 4-emotion references (local, $0.00).

Reuses build_promo_v3.py for shots, titles, BGM ducking, the -14 LUFS master and the 1080p render, and overrides only:
  * voice   - every line synthesized with mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit (ICL, alpha 0), routed to one of the
              4 Vishnu emotion clips in assets/voice_refs/vishnu_emotions/ by beat:
                01_excited_thrilled            hooks, breakthroughs, pipeline reveals
                02_warm_nostalgic              the author's voice, the documentary result, the story / finale
                04_tense_fearful_excitement    the 200 GB problem and the three gates
  * finalize- every line normalized to -18.0 LUFS with 25 ms head/tail fades (raised-cosine), 48 kHz mono
  * qa      - duration, 1080p30 h264, -14 LUFS +/- 0.5, true peak <= -1.5 dBTP, black/freeze, all 10 Veo scenes,
              per-line reference routing, Whisper read-back, contact sheet

Stages (repo venv, never `uv run`; GEMINI_API_KEY is removed on start-up):

    .venv/bin/python projects/momentiq_tech_explainer/build_promo_v3_vishnu.py voice
    .venv/bin/python projects/momentiq_tech_explainer/build_promo_v3_vishnu.py build
    .venv/bin/python projects/momentiq_tech_explainer/build_promo_v3_vishnu.py qa

Everything it writes lives under projects/momentiq_tech_explainer/v3_vishnu/ plus the final MP4. The earlier v3 outputs
(v3/, momentiq_promo_v3_1080p.mp4) are not touched.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
REF_DIR = REPO / "assets" / "voice_refs" / "vishnu_emotions"
REF_SET_LABEL = "vishnu_4emo_icl"
ENGINE_PREFIX = "qwen3_1.7b_vishnu_4emo_icl"
VO_TARGET_LUFS = -18.0
FADE_SEC = 0.025
CLARITY_MIN = 0.90

# beat -> Vishnu reference clip (see module docstring)
BUCKET: dict[str, str] = {
    "L01": "01_excited_thrilled",            # hook
    "L02": "04_tense_fearful_excitement",    # 200 GB problem
    "L03": "04_tense_fearful_excitement",    # 353 files / 4 h of raw video
    "L04": "01_excited_thrilled",            # "I built an AI director"
    "L05": "01_excited_thrilled",
    "L06": "01_excited_thrilled",
    "L07": "01_excited_thrilled",
    "L08": "01_excited_thrilled",
    "L09": "01_excited_thrilled",
    "L10": "01_excited_thrilled",
    "L11": "01_excited_thrilled",
    "L12": "01_excited_thrilled",
    "L13": "02_warm_nostalgic",              # "my own voice, cloned"
    "L14": "01_excited_thrilled",
    "L15": "04_tense_fearful_excitement",    # the gates
    "L16": "04_tense_fearful_excitement",
    "L17": "04_tense_fearful_excitement",
    "L18": "02_warm_nostalgic",              # the finished documentary
    "L19": "01_excited_thrilled",
    "L20": "01_excited_thrilled",
    "L21": "02_warm_nostalgic",              # closing emotional line
    "L22": "02_warm_nostalgic",              # finale
}

OUT_MP4 = HERE / "momentiq_promo_v3_vishnu_voice_1080p.mp4"
VARIANT_DIR = "v3_vishnu"
# Same rule as build_promo_v3.review_dir(): MOMENTIQ_REVIEW_DIR, else the author's review folder if present, else the repo.
_AUTHOR_REVIEW_DIR = Path("/Users/vishnunarayanvenugopal/.gemini/antigravity/brain/f941d749-6962-4201-92f4-a667eb5ba12a")
_REVIEW_DIR = (Path(os.environ["MOMENTIQ_REVIEW_DIR"]).expanduser() if os.environ.get("MOMENTIQ_REVIEW_DIR")
               else _AUTHOR_REVIEW_DIR if _AUTHOR_REVIEW_DIR.is_dir() else HERE / VARIANT_DIR)
CONTACT = _REVIEW_DIR / "momentiq_promo_v3_vishnu_contact_sheet.jpg"

# Load the base promo module by path (its name has no package, and it is not importable as `build_promo_v3`).
_spec = importlib.util.spec_from_file_location("build_promo_v3_base", HERE / "build_promo_v3.py")
bp = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(bp)

# Isolate every intermediate and the output from the original v3 run.
bp.V3 = HERE / VARIANT_DIR
bp.WORK = bp.V3 / "work"
bp.SHOTS = bp.V3 / "shots"
bp.OUT_MP4 = OUT_MP4
bp.CONTACT = CONTACT
bp.VOICE_ENV = {
    "VIDX_TTS_ENGINE": "qwen3_creator",   # local Qwen3-TTS 1.7B Base 8-bit (MLX); the Vishnu refs are routed below
    "VIDX_VISHNU_QLORA_ALPHA": "0",       # pure ICL, no adapter
    "VIDX_TTS_TAKES": "3",
}
bp.VOICE_MOOD = "open_road_euphoria"      # pacing / EQ profile (1.1x YouTube profile), same as the original v3 register
MANIFEST = bp.V3 / "voice_manifest.json"
VO_CACHE = bp.V3 / "vo_cache"


def log(msg: str) -> None:
    print(msg, flush=True)


def _ensure_src_path() -> None:
    if str(bp.REPO / "src") not in sys.path:
        sys.path.insert(0, str(bp.REPO / "src"))


# ----------------------------------------------------------------------------------------------------------------------
# Stage 1: voice
# ----------------------------------------------------------------------------------------------------------------------
def stage_voice(only: list[str] | None = None) -> None:
    bp.disk_guard()
    removed = bp.zero_cost_env()
    os.environ.update(bp.VOICE_ENV)
    log(f"zero-cost env: removed paid keys {removed or 'none'}; engine pinned: {bp.VOICE_ENV}; refs={REF_DIR.name}")
    _ensure_src_path()
    from vidx.m05_audio import storyteller_tts as tts  # noqa: WPS433

    current: dict[str, str] = {"key": ""}

    def _resolve_mood_reference(mood: str, ref_set: str) -> dict[str, Any]:
        canon = tts.canonical_mood(mood) or "midnight_campfire_intimacy"
        _, _, _, yt_refs = tts._active_yt_voice_profile()
        _, _, base_temp, min_wpm, max_wpm, eq_af = yt_refs.get(canon, yt_refs["midnight_campfire_intimacy"])
        key = current["key"]
        if not key:
            raise RuntimeError("reference bucket not set for this line")
        return {
            "wav": REF_DIR / f"{key}.wav",
            "ref_text": (REF_DIR / f"{key}.txt").read_text(encoding="utf-8").strip(),
            "base_temp": base_temp,
            "min_wpm": min_wpm,
            "max_wpm": max_wpm,
            "eq_af": eq_af,
            "ref_set": REF_SET_LABEL,
        }

    tts._resolve_mood_reference = _resolve_mood_reference
    tts._resolve_voice_plan = lambda mood: (REF_SET_LABEL, 0.0)  # alpha 0: no QLoRA, pure ICL with the Vishnu refs

    VO_CACHE.mkdir(parents=True, exist_ok=True)
    rows: dict[str, dict[str, Any]] = {}
    if MANIFEST.exists():
        rows = {r["id"]: r for r in json.loads(MANIFEST.read_text())["lines"]}
    for lid, text in bp.LINES:
        if only and lid not in only:
            continue
        key = BUCKET[lid]
        if lid in rows and Path(rows[lid]["wav"]).exists() and rows[lid]["text"] == text and rows[lid].get("ref_key") == key \
                and rows[lid].get("clarity_ratio", 0) >= CLARITY_MIN:
            log(f"{lid}: cached ({rows[lid]['dur']:.2f}s, clarity {rows[lid]['clarity_ratio']:.2f}, ref {key})")
            continue
        current["key"] = key
        best: dict[str, Any] | None = None
        for takes in ("3", "5", "7"):  # takes is part of the cache digest -> a genuinely new synthesis on retry
            os.environ["VIDX_TTS_TAKES"] = takes
            wav, dur, engine = tts.pre_synthesize_calm_narration(text, VO_CACHE, scene_emotion=bp.VOICE_MOOD)
            if wav is None:
                raise SystemExit(f"{lid}: synthesis failed (engine={engine})")
            mp = Path(str(wav) + ".meta.json")
            meta = json.loads(mp.read_text()) if mp.exists() else {}
            ratio, heard = bp.readback_ratio(Path(str(wav)), text)
            cand = {"id": lid, "text": text, "wav": str(wav), "dur": float(dur), "engine": engine, "clarity_ratio": float(ratio),
                    "heard": heard, "wpm_pre_stretch": meta.get("wpm_pre_stretch"), "ref_wav": str(REF_DIR / f"{key}.wav"),
                    "ref_key": key, "ref_set": REF_SET_LABEL, "qlora_alpha": meta.get("qlora_alpha"), "takes": takes}
            log(f"{lid}: {dur:5.2f}s  {engine}  clarity={ratio:.2f}  takes={takes}  ref={key}")
            if best is None or cand["clarity_ratio"] > best["clarity_ratio"]:
                best = cand
            if cand["clarity_ratio"] >= CLARITY_MIN:
                break
        assert best is not None
        rows[lid] = best
        MANIFEST.write_text(json.dumps({"engine_prefix": ENGINE_PREFIX, "mood": bp.VOICE_MOOD, "env": bp.VOICE_ENV, "ref_set": REF_SET_LABEL,
                                        "refs": {k: f"{k}.wav" for k in sorted(set(BUCKET.values()))},
                                        "lines": [rows[k] for k, _ in bp.LINES if k in rows]}, indent=1))
        bp.disk_guard()
    tts.release_storyteller_tts_cache()
    engines = {r["engine"] for r in rows.values()}
    keys = {r["ref_key"] for r in rows.values()}
    log(f"voice done: {len(rows)}/{len(bp.LINES)} lines; engines={engines}; refs used={sorted(keys)}")
    if len(rows) != len(bp.LINES):
        raise SystemExit(f"FAIL: {len(bp.LINES) - len(rows)} line(s) still missing")


# ----------------------------------------------------------------------------------------------------------------------
# Stage 2 helper: per-line -18 LUFS, 25 ms raised-cosine fades, 48 kHz mono (replaces the RMS-matched v3 finalize)
# ----------------------------------------------------------------------------------------------------------------------
def finalize_voice_vishnu() -> dict[str, dict[str, Any]]:
    import numpy as np
    from scipy.io import wavfile

    _ensure_src_path()
    from vidx.m05_audio.audio import measure_loudness

    if not MANIFEST.exists():
        raise SystemExit("voice manifest missing; run `voice` first")
    man = json.loads(MANIFEST.read_text())
    rows = {r["id"]: r for r in man["lines"]}
    missing = [lid for lid, _ in bp.LINES if lid not in rows]
    if missing:
        raise SystemExit(f"voice lines missing: {missing}; run `voice` first")
    bad = [lid for lid, _ in bp.LINES if rows[lid]["ref_key"] != BUCKET[lid] or not str(rows[lid]["engine"]).startswith("qwen3")]
    if bad:
        raise SystemExit(f"voice routing does not match BUCKET for {bad}; re-run `voice`")

    out_dir = bp.V3 / "vo_final"
    out_dir.mkdir(parents=True, exist_ok=True)
    trim_dir = bp.WORK / "vo_trim"
    trim_dir.mkdir(parents=True, exist_ok=True)
    final: dict[str, dict[str, Any]] = {}
    for lid, text in bp.LINES:
        sr, x = wavfile.read(rows[lid]["wav"])
        x = x.astype(np.float32) / 32768.0 if x.dtype == np.int16 else x.astype(np.float32)
        x = x.reshape(-1) if x.ndim == 1 else x.mean(axis=1)
        win = int(0.01 * sr)
        env = np.sqrt(np.convolve(x * x, np.ones(win) / win, mode="same") + 1e-12)
        idx = np.where(env > 10 ** (-46 / 20))[0]
        s0, s1 = max(0, int(idx[0]) - int(0.03 * sr)), min(len(x), int(idx[-1]) + int(0.09 * sr))
        x = x[s0:s1]
        speech = len(x) / sr
        tmp = trim_dir / f"{lid}.wav"
        wavfile.write(tmp, sr, (np.clip(x, -0.999, 0.999) * 32767).astype(np.int16))
        measured = float(measure_loudness(tmp, target_lufs=VO_TARGET_LUFS)["input_i"])
        if not math.isfinite(measured) or measured <= -69.0:
            raise SystemExit(f"{lid}: line too quiet to normalize ({measured} LUFS)")
        gain_db = VO_TARGET_LUFS - measured
        out = out_dir / f"{lid}.wav"
        af = (f"volume={gain_db:.4f}dB,aresample=48000,"
              f"afade=t=in:st=0:d={FADE_SEC}:curve=hsin,afade=t=out:st={max(0.0, speech - FADE_SEC):.4f}:d={FADE_SEC}:curve=hsin,"
              f"alimiter=limit=0.95:level=disabled")
        bp.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", tmp, "-af", af, "-ar", 48000, "-ac", 1, "-c:a", "pcm_s16le", out])
        post = float(measure_loudness(out, target_lufs=VO_TARGET_LUFS)["input_i"])
        d = bp.probe(out)
        words = len(text.split())
        final[lid] = dict(wav=out, dur=d, tempo=1.0, gain=round(10 ** (gain_db / 20), 4), ref_key=BUCKET[lid],
                          pre_lufs=round(measured, 2), post_lufs=round(post, 2),
                          wpm_in=round(words / speech * 60.0, 1), wpm_out=round(words / d * 60.0, 1))
    worst = max(abs(f["post_lufs"] - VO_TARGET_LUFS) for f in final.values())
    log(f"voice finalized: 22 lines at {VO_TARGET_LUFS} LUFS (worst |err| {worst:.2f} LU); "
        f"wpm {min(f['wpm_out'] for f in final.values()):.0f}-{max(f['wpm_out'] for f in final.values()):.0f}")
    (bp.V3 / "voice_finalize.json").write_text(json.dumps({lid: {k: (str(v) if k == "wav" else v) for k, v in f.items()} for lid, f in final.items()}, indent=1))
    return final


# Replace the base module's voice finalize so its stage_build picks up the Vishnu version.
bp.finalize_voice = finalize_voice_vishnu


# ----------------------------------------------------------------------------------------------------------------------
# Shot fit: the new voice timings can ask a Veo / real clip for more source seconds than it has. Examples from this run:
#   veo07  8.13 s cut from an 8.00 s clip at speed 1.00  -> speed 0.976  (2.4 % slower)
#   veo08  10.50 s cut from 8.00 s at the designed 0.80x -> speed 0.756  (5.5 % slower than 0.80x)
# The additional slowdown relative to the designed speed is capped at 6 %; beyond that the build stops instead of
# silently changing the shot.
# ----------------------------------------------------------------------------------------------------------------------
_base_render_shot = bp.render_shot
MAX_EXTRA_SLOWDOWN = 0.94  # fit / designed speed must stay >= 0.94


def _render_shot_fit(s: dict[str, Any], out: Path, seg: Any = None) -> None:
    if s["kind"] in ("veo", "real", "aroll"):
        dur = s["frames"] / bp.FPS
        speed = float(s.get("speed", 1.0))
        avail = bp.probe(s["src"])
        if s["ss"] + dur * speed > avail + 0.05:
            fit = (avail - s["ss"] - 0.06) / dur
            rel = fit / speed
            if rel < MAX_EXTRA_SLOWDOWN:
                raise SystemExit(f"{s['tag']}: needs {dur:.2f}s at speed {speed:.2f} from a {avail:.2f}s source; "
                                 f"fitting needs speed {fit:.3f} ({(1 - rel) * 100:.1f} % extra slowdown, cap 6 %)")
            s["speed"] = round(min(speed, fit), 4)
            log(f"  fit {s['tag']}: {dur:.2f}s from {avail:.2f}s source -> speed {speed:.3f} -> {s['speed']:.4f}")
    return _base_render_shot(s, out, seg)


bp.render_shot = _render_shot_fit


# ----------------------------------------------------------------------------------------------------------------------
# Stage 3: QA (per-line reference routing replaces the base module's single-reference check)
# ----------------------------------------------------------------------------------------------------------------------
def stage_qa() -> None:
    from PIL import Image, ImageDraw

    rep: dict[str, Any] = {}
    tl = json.loads((bp.V3 / "timeline.json").read_text())
    out = bp.OUT_MP4
    vi = bp.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_frames:format=duration,size",
                 "-of", "json", out])
    j = json.loads(vi.stdout)
    st, fm = j["streams"][0], j["format"]
    dur = float(fm["duration"])
    rep["video"] = dict(codec=st["codec_name"], size=f"{st['width']}x{st['height']}", fps=st["r_frame_rate"], duration=dur,
                        planned=tl["total"], mb=round(int(fm["size"]) / 1e6, 1))
    ok_dur = abs(dur - tl["total"]) <= 0.15 and 140.0 <= dur <= 165.0
    ok_fmt = (st["width"], st["height"]) == (1920, 1080) and st["r_frame_rate"] == "30/1" and st["codec_name"] == "h264"

    i, _ = bp.lufs_of(out)
    r = bp.subprocess.run(["ffmpeg", "-nostdin", "-nostats", "-i", str(out), "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True)
    tpk = float(re.search(r"True peak:\s+Peak:\s+(-?[\d.]+) dBFS", r.stderr.split("Summary:")[-1]).group(1))
    rep["audio"] = dict(integrated_lufs=i, true_peak_dbtp=tpk)
    ok_loud = abs(i + 14.0) <= 0.5 and tpk <= -1.5

    bd = bp.subprocess.run(["ffmpeg", "-nostdin", "-nostats", "-i", str(out), "-vf", "blackdetect=d=0.04:pic_th=0.98:pix_th=0.10", "-an", "-f", "null", "-"],
                           capture_output=True, text=True)
    black = re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", bd.stderr)
    fz = bp.subprocess.run(["ffmpeg", "-nostdin", "-nostats", "-i", str(out), "-vf", "freezedetect=n=-55dB:d=0.4", "-an", "-f", "null", "-"],
                           capture_output=True, text=True)
    frozen = re.findall(r"freeze_start: ([\d.]+)", fz.stderr)
    rep["black_segments"], rep["frozen_segments"] = black, frozen

    strings = [t["text"] for t in tl["titles"]] + [text for _, text in bp.LINES]
    hits = [s for s in strings for b in bp.BANNED if b in s.lower()]
    rep["placeholder_hits"] = hits
    rep["max_words_on_screen"] = max(t["words"] for t in tl["titles"])
    rep["titles"] = [t["text"] for t in tl["titles"]]

    man = json.loads(MANIFEST.read_text())
    lines_ok = {r_["id"]: (r_.get("ref_key") == BUCKET[r_["id"]] and str(r_["engine"]).startswith("qwen3")) for r_ in man["lines"]}
    fin = json.loads((bp.V3 / "voice_finalize.json").read_text())
    loud_lines = {lid: f["post_lufs"] for lid, f in fin.items()}
    rep["voice"] = dict(lines=len(man["lines"]), refs_used=sorted({BUCKET[k] for k in BUCKET}), min_readback=min(r_["clarity_ratio"] for r_ in man["lines"]),
                        line_lufs_worst_err=round(max(abs(v - VO_TARGET_LUFS) for v in loud_lines.values()), 2))
    ok_voice = len(lines_ok) == len(bp.LINES) and all(lines_ok.values()) and rep["voice"]["line_lufs_worst_err"] <= 0.5

    veo_used = sorted({s["tag"] for g in tl["groups"] for s in g["shots"] if s["kind"] == "veo"})
    rep["veo_used"] = veo_used
    ok_veo = veo_used == [f"veo{n:02d}" for n in range(1, 11)]

    wav = bp.WORK / "final_mix_check.wav"
    bp.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", out, "-vn", "-ac", 1, "-ar", 16000, wav])
    import mlx_whisper  # type: ignore[import-not-found]

    heard = str(mlx_whisper.transcribe(str(wav), path_or_hf_repo="mlx-community/whisper-large-v3-turbo", language="en").get("text", ""))
    exp_all = " ".join(t for _, t in bp.LINES).replace("Moment I Q", "MomentIQ")
    have = set(bp.norm_words(heard))
    exp_w = [w for w in bp.norm_words(exp_all) if len(w) >= 3 and w not in {"and", "the"}]
    hit = sum(1 for e in exp_w if e in have or any(h.startswith(e[:4]) or e.startswith(h[:4]) for h in have if len(h) >= 4 and len(e) >= 4))
    rep["final_mix_readback"] = round(hit / len(exp_w), 3)
    wav.unlink()

    rep["checks"] = dict(final_mix_readback=rep["final_mix_readback"] >= 0.92, duration=ok_dur, format=ok_fmt, loudness=ok_loud,
                         black=not black, frozen=not frozen, placeholders=not hits, voice_routing=ok_voice, all_10_veo_used=ok_veo)
    rep["pass"] = all(rep["checks"].values())
    (bp.V3 / "qa_report.json").write_text(json.dumps(rep, indent=1))

    ims = []
    tmp = bp.WORK / "qa_frame.png"
    for k in range(12):
        t = dur * (k + 0.5) / 12
        bp.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-ss", t, "-i", out, "-frames:v", 1, "-vf", "scale=640:360", tmp])
        im = Image.open(tmp).convert("RGB")
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, 92, 20), fill=(0, 0, 0))
        d.text((6, 4), f"{int(t // 60)}:{t % 60:04.1f}", fill=(255, 255, 0), font=bp.font(14, "Semibold"))
        ims.append(im)
    sheet = Image.new("RGB", (640 * 4, 360 * 3))
    for k, im in enumerate(ims):
        sheet.paste(im, ((k % 4) * 640, (k // 4) * 360))
    bp.CONTACT.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(bp.CONTACT, quality=88)
    log(json.dumps(rep, indent=1))
    log(f"QA {'PASS' if rep['pass'] else 'FAIL'}; contact sheet -> {bp.CONTACT}")
    if not rep["pass"]:
        raise SystemExit(1)


# ----------------------------------------------------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["voice", "build", "qa", "all"])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--skip-shots", action="store_true")
    a = ap.parse_args()
    bp.V3.mkdir(exist_ok=True)
    if a.stage in ("voice", "all"):
        stage_voice(a.only)
    if a.stage in ("build", "all"):
        bp.stage_build(a.skip_shots)
    if a.stage in ("qa", "all"):
        stage_qa()
