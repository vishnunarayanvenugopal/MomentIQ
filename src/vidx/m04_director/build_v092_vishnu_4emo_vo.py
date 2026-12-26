"""v0.9.2 narration re-voiced with Vishnu's 4 emotion references (local Qwen3-TTS 1.7B ICL), audio re-master, 4K audio remux.

The already-rendered 4K picture (`plan_v092_final_4k_youtube_16x9.mp4`) is NOT re-rendered. Only the narration, the master
WAV and the audio track change. The timeline is the existing `04_plan` JSON, loaded as-is, so cuts and VO spans stay identical.

* ``vo``     - pre-synthesize every VO line of that plan (`pre_synthesize_calm_narration`, cache digest identical to the audio
               stage's) with Qwen3-TTS 1.7B Base ICL. Reference = one of the 4 Vishnu emotion clips + its verbatim transcript.
               Each line is then normalized to -18 LUFS with 25 ms raised-cosine head/tail fades.
* ``master`` - `run_audio_pipeline` on a copy of the plan under a new plan id (so the v0.9.2 master is never overwritten),
               replaying the ``vo`` cache. The master is renamed to ``plan_v092_final_4k_youtube_16x9_master_vishnu_4emo.wav``.
* ``remux``  - ``-c:v copy -c:a aac -b:a 320k -movflags +faststart`` onto the existing 4K video.
* ``verify`` - `m07_verify.run_verify_pipeline` on the new MP4.

Run (repo root, repo venv, no cloud keys)::

    env -u GEMINI_API_KEY PYTHONPATH=src .venv/bin/python -m vidx.m04_director.build_v092_vishnu_4emo_vo --stages vo,fit,master,remux,verify
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
PROJECT_DIR = REPO_ROOT / "projects" / "full_bike_trip_film"
SRC_PLAN_ID = "plan_v092_final_4k_youtube_16x9"
NEW_PLAN_ID = "plan_v092_final_4k_youtube_16x9_vishnu_4emo"
PLAN_JSON = PROJECT_DIR / "04_plan" / f"{SRC_PLAN_ID}.json"
REFS_DIR = REPO_ROOT / "assets" / "voice_refs" / "vishnu_emotions"
CACHE_DIR = PROJECT_DIR / "05_audio" / "_vo_cache_v092_vishnu_4emotions"
AUDIO_DIR = PROJECT_DIR / "05_audio"
RENDER_DIR = PROJECT_DIR / "06_render"
SRC_MP4 = RENDER_DIR / f"{SRC_PLAN_ID}.mp4"
SRC_RENDER_JSON = RENDER_DIR / f"{SRC_PLAN_ID}_render_output.json"
MASTER_WAV = AUDIO_DIR / f"{SRC_PLAN_ID}_master_vishnu_4emo.wav"
OUT_MP4 = RENDER_DIR / f"{SRC_PLAN_ID}_vishnu_voice.mp4"
REF_SET_LABEL = "vishnu_4emo_icl"
VO_TARGET_LUFS = -18.0
MASTER_TARGET_LUFS = -14.0
MANIFEST = CACHE_DIR / "manifest_v092_vishnu_4emotions.json"
# Clip 13 (16-word tiger-reserve line, 6.20 s cut slot, lead-in 0.62 s after a breath_silence_cut): the 7.24 s take cannot pass
# the strict VO-fit check (take + lead <= window + 0.08) unless it is sped up and its lead-in trimmed. Applied to this line only.
CLIP13_FILE = "vo_v083_11x_44cabc8bb449.wav"
CLIP13_ATEMPO = 1.25  # pitch-preserving ffmpeg atempo, stacked on the take's existing 1.08 pre-stretch
CLIP13_LEAD_IN_SEC = 0.37  # 0.62 -> 0.37 (trim 0.25 s) for this line only
CLIP13_BACKUP_DIR = AUDIO_DIR / "_backup_v092_clip13_pre_atempo"
# Clip 81 (gaur line, 2-clip L-cut span, 11.6 s window, lead 0.32 s): the 11.42 s take (already 1.046x pre-stretched) misses the
# strict audio-stage limit (take + lead <= window + 0.08) by 0.06 s. A gentle 1.06x pitch-preserving atempo fixes it.
CLIP81_FILE = "vo_v083_11x_69e34f1fe18d.wav"
CLIP81_ATEMPO = 1.06
ATEMPO_BACKUP_DIR = AUDIO_DIR / "_backup_v092_pre_atempo_fixes"

# bucket -> reference clip (basename of REFS_DIR/<name>.wav and .txt)
REF_KEYS = ("01_excited_thrilled", "02_warm_nostalgic", "03_playful_amused", "04_tense_fearful_excitement")


_REDRAW: dict[str, Any] = {}
_CURRENT: dict[str, Any] = {}  # scene emotion of the line being synthesized (the pipeline only hands us the resolved mood)


def bucket_for_mood(mood: str) -> str:
    """Map a creator mood / scene emotion to one of the 4 Vishnu references (checked in this order)."""
    m = mood.lower()
    if any(k in m for k in ("tense", "tension", "suspense", "thrill", "eerie", "wild", "fear")):
        return "04_tense_fearful_excitement"
    if any(k in m for k in ("playful", "amus", "funny", "lighthearted", "cheek", "humor", "humour")):
        return "03_playful_amused"
    if any(k in m for k in ("excit", "awe", "euphor", "triumph", "festiv", "anticipat", "dawn")):
        return "01_excited_thrilled"
    return "02_warm_nostalgic"  # warm / nostalgic / tender / grateful / reflective / calm / intimacy and any unknown mood


def bucket_for_line(mood: str, emotion: str | None) -> str:
    """The beat's explicit scene emotion decides when present (e.g. `thrilled_wide_eyed` -> tense/thrill), else the mood."""
    return bucket_for_mood(emotion) if emotion else bucket_for_mood(mood)


def _log(msg: str) -> None:
    print(f"[v092_vishnu] {msg}", flush=True)


def _resolve_ref(mood: str, ref_set: str) -> dict[str, Any]:
    """Drop-in for `storyteller_tts._resolve_mood_reference`: Vishnu emotion clip + its verbatim transcript.

    Pacing (base_temp, WPM window) and the EQ chain come from the same per-mood YouTube profile the pipeline uses,
    so only the voice identity and the emotional reference change.
    """
    from vidx.m05_audio import storyteller_tts as T

    mood = T.canonical_mood(mood) or "midnight_campfire_intimacy"
    _, _, _, yt_refs = T._active_yt_voice_profile()
    _, _, base_temp, min_wpm, max_wpm, eq_af = yt_refs.get(mood, yt_refs["midnight_campfire_intimacy"])
    key = bucket_for_line(mood, _CURRENT.get("emotion"))
    if _REDRAW.get("mood") == mood:  # targeted re-draw only (never active for the cached lines)
        base_temp = float(_REDRAW["temp"])
    return {
        "wav": REFS_DIR / f"{key}.wav",
        "ref_text": (REFS_DIR / f"{key}.txt").read_text(encoding="utf-8").strip(),
        "base_temp": base_temp,
        "min_wpm": min_wpm,
        "max_wpm": max_wpm,
        "eq_af": eq_af,
        "ref_set": REF_SET_LABEL,
    }


def install_patches() -> None:
    """Route the pipeline's Qwen3 path to the 4 Vishnu refs with pure base ICL (QLoRA alpha 0). Must run before any synthesis."""
    os.environ["VIDX_TTS_ENGINE"] = "qwen3_creator"  # local Qwen3-TTS 1.7B Base 8-bit; part of the cache digest
    os.environ.pop("GEMINI_API_KEY", None)  # $0 cloud spend: never reach a paid API
    os.environ["VIDX_TTS_CACHE_DIR"] = str(CACHE_DIR)
    from vidx.m05_audio import storyteller_tts as T

    T._resolve_mood_reference = _resolve_ref
    T._resolve_voice_plan = lambda mood: (REF_SET_LABEL, 0.0)  # alpha 0 == no QLoRA, pure ICL with the new refs
    _install_clip13_lead_override()


def _clip13_text() -> str:
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return next(r["text"] for r in man["rows"] if r["file"] == CLIP13_FILE)


def _install_clip13_lead_override() -> None:
    """audio.py binds `synthesize_storyteller_narration` by name, so patch its module global: only clip 13's lead-in changes."""
    import vidx.m05_audio.audio as audio_mod

    text13 = _clip13_text()
    orig = audio_mod.synthesize_storyteller_narration
    if getattr(orig, "_clip13_wrapped", False):
        return

    def _wrapped(text: str, out_wav: Path, target_dur: float, *args: Any, lead_in_sec: float = 0.30, **kw: Any):
        if " ".join(text.strip().split()) == text13:
            lead_in_sec = CLIP13_LEAD_IN_SEC
        return orig(text, out_wav, target_dur, *args, lead_in_sec=lead_in_sec, **kw)

    _wrapped._clip13_wrapped = True  # type: ignore[attr-defined]
    audio_mod.synthesize_storyteller_narration = _wrapped


def _load_plan(plan_id: str | None = None) -> Any:
    from vidx.core.schemas import EditPlan

    plan = EditPlan.model_validate_json(PLAN_JSON.read_text(encoding="utf-8"))
    return plan if plan_id is None else plan.model_copy(update={"plan_id": plan_id})


def _normalize_vo(path: Path) -> dict[str, float]:
    """-18 LUFS + 25 ms raised-cosine head/tail fades (+ soft peak ceiling), re-measured once."""
    from scipy.io import wavfile

    from vidx.m04_director.build_v092_chatterbox_vo import _fade, _limit_peaks
    from vidx.m05_audio.audio import measure_loudness

    sr, raw = wavfile.read(str(path))
    x = raw.astype(np.float32)
    if np.issubdtype(raw.dtype, np.integer):
        x = x / float(np.iinfo(raw.dtype).max)
    x = x.reshape(-1) if x.ndim == 1 or x.shape[1] == 1 else x.mean(axis=1)
    measured = measure_loudness(path, target_lufs=VO_TARGET_LUFS)["input_i"]
    if not np.isfinite(measured) or measured <= -69.0:
        raise RuntimeError(f"line too quiet to normalize: {path.name} ({measured} LUFS)")
    out = _limit_peaks(_fade(x * np.float32(10.0 ** ((VO_TARGET_LUFS - measured) / 20.0)), sr), sr)
    wavfile.write(str(path), sr, out.astype(np.float32))
    m2 = measure_loudness(path, target_lufs=VO_TARGET_LUFS)["input_i"]
    return {"pre_lufs": round(float(measured), 2), "post_lufs": round(float(m2), 2), "peak": round(float(np.max(np.abs(out))), 4)}


def stage_vo() -> dict[str, Any]:
    from vidx.m05_audio import storyteller_tts as T

    install_patches()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    plan = _load_plan()
    uniq: dict[tuple[str, str | None], None] = {}
    for c in plan.clips:
        if c.voiceover_text:
            uniq.setdefault((" ".join(c.voiceover_text.strip().split()), c.scene_emotion), None)
    _log(f"plan clips with VO={sum(1 for c in plan.clips if c.voiceover_text)} unique VO lines={len(uniq)}")
    before = {p.name for p in CACHE_DIR.glob("*.wav")}
    prev = {r["text"]: r for r in json.loads(MANIFEST.read_text(encoding="utf-8"))["rows"]} if MANIFEST.exists() else {}
    rows: list[dict[str, Any]] = []
    for i, (clean, emo) in enumerate(uniq, 1):
        t0 = time.time()
        mood = T.infer_creator_mood(clean, explicit_emotion=emo)
        old = prev.get(clean)
        if old and old.get("ref") != bucket_for_line(mood, emo):  # reference changed for this line -> re-voice it
            for p in (CACHE_DIR / old["file"], (CACHE_DIR / old["file"]).with_suffix(".meta.json"), (CACHE_DIR / old["file"]).with_suffix(".vnorm")):
                p.unlink(missing_ok=True)
            _log(f"re-voicing {old['file']}: {old.get('ref')} -> {bucket_for_line(mood, emo)}")
        _CURRENT.clear()
        _CURRENT["emotion"] = emo
        try:
            wav, nat, eng = T.pre_synthesize_calm_narration(clean, CACHE_DIR, scene_emotion=emo)
        finally:
            _CURRENT.clear()
        if wav is None:
            raise RuntimeError(f"no VO produced for {clean[:60]!r} (engine={eng})")
        marker = Path(wav).with_suffix(".vnorm")  # sidecar: this line was already normalized (resumable, no double fades)
        if marker.exists():
            norm = {"pre_lufs": float("nan"), "post_lufs": VO_TARGET_LUFS, "peak": float("nan")}
        else:
            norm = _normalize_vo(Path(wav))
            marker.write_text("1", encoding="utf-8")
        row = {"file": Path(wav).name, "mood": mood, "emotion": emo, "ref": bucket_for_line(mood, emo), "engine": eng, "dur_sec": round(float(nat), 3),
               "gen_sec": round(time.time() - t0, 1), **norm, "text": clean}
        rows.append(row)
        _log(f"[{i}/{len(uniq)}] {row['file']} emotion={emo} mood={mood} ref={row['ref']} dur={nat:.2f}s lufs={norm['post_lufs']} "
             f"gen={row['gen_sec']}s engine={eng}")
    after = {p.name for p in CACHE_DIR.glob("*.wav")}
    manifest = {
        "engine": "qwen3_1.7b_base_8bit_icl_vishnu_4emotions", "model": T.DEFAULT_QWEN3_MODEL, "ref_set": REF_SET_LABEL,
        "refs": {k: {"wav": f"assets/voice_refs/vishnu_emotions/{k}.wav",
                     "ref_text": (REFS_DIR / f"{k}.txt").read_text(encoding="utf-8").strip()} for k in REF_KEYS},
        "target_lufs": VO_TARGET_LUFS, "fade_sec": 0.025, "lines": len(uniq), "new_files": sorted(after - before),
        "rows": sorted(rows, key=lambda r: r["file"]),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    _log(f"VO cache {CACHE_DIR.relative_to(REPO_ROOT)}: {len(uniq)} lines, {len(after - before)} newly synthesized")
    return manifest

FIT_MAX_NATURAL_SEC = 5.90  # re-drawn natural take must fit window - lead-in with no stretch at all
FIT_TEMPS = (0.80, 0.70, 0.60, 0.90, 0.75, 0.65)


def stage_fit() -> list[dict[str, Any]]:
    """Re-draw any VO take the audio stage would refuse (it never truncates speech).

    Flag rule = the audio stage's own: `take/1.05 + lead_in > window + 0.08` overflows. Only those lines are re-synthesized,
    with a different sampling temperature for that mood (the cache digest does not include temperature, so the audio stage
    still hits the cache). The plan's windows were sized from the Chatterbox durations, so a Qwen3 take can run long.
    """
    from vidx.m05_audio import storyteller_tts as T

    install_patches()
    plan = _load_plan()
    n = len(plan.clips)
    durs = []
    for i, c in enumerate(plan.clips):
        has_xf = i < n - 1 and c.transition_out.startswith("xfade_")
        spd = max(0.5, min(2.0, float(c.speed or 1.0)))
        durs.append(max(0.2, (c.out_sec - c.in_sec) / spd - (c.transition_dur_sec if has_xf else 0.0)))
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    by_text = {r["text"]: r for r in man["rows"]}
    fixed: list[dict[str, Any]] = []
    for i, c in enumerate(plan.clips):
        if not c.voiceover_text:
            continue
        span_n = max(1, int(getattr(c, "vo_span_clips", 1) or 1))
        eff = 1
        for k in range(1, span_n):
            if i + k < n and not plan.clips[i + k].has_original_speech and not plan.clips[i + k].voiceover_text:
                eff += 1
            else:
                break
        window = sum(durs[i : i + eff])
        lead = 0.36 if i == 0 else 0.32
        if i > 0 and plan.clips[i - 1].transition_out == "breath_silence_cut":
            lead = max(lead, 0.62)
        clean = " ".join(c.voiceover_text.strip().split())
        row = by_text[clean]
        if row["dur_sec"] / 1.05 + lead <= window + 0.08:
            continue
        mood = T.infer_creator_mood(clean, explicit_emotion=c.scene_emotion)
        _log(f"clip {i}: take {row['dur_sec']:.2f}s, window {window:.2f}s (lead {lead}) overflows -> re-drawing ({mood})")
        wav_path = CACHE_DIR / row["file"]
        done = False
        for temp in FIT_TEMPS:
            for p in (wav_path, wav_path.with_suffix(".meta.json"), wav_path.with_suffix(".vnorm")):
                p.unlink(missing_ok=True)
            _REDRAW.clear()
            _REDRAW.update({"mood": T.canonical_mood(mood) or mood, "temp": temp})
            _CURRENT.clear()
            _CURRENT["emotion"] = c.scene_emotion
            try:
                wav, nat, eng = T.pre_synthesize_calm_narration(clean, CACHE_DIR, scene_emotion=c.scene_emotion)
            finally:
                _REDRAW.clear()
                _CURRENT.clear()
            if wav is None:
                continue
            _log(f"  base_temp {temp}: {nat:.2f}s ({eng})")
            if nat <= FIT_MAX_NATURAL_SEC:
                norm = _normalize_vo(Path(wav))
                Path(wav).with_suffix(".vnorm").write_text("1", encoding="utf-8")
                row.update({"file": Path(wav).name, "dur_sec": round(float(nat), 3), "engine": eng, "fit_base_temp": temp, **norm})
                fixed.append({"clip": i, "file": Path(wav).name, "dur_sec": round(float(nat), 3), "base_temp": temp})
                done = True
                break
        if not done:
            raise RuntimeError(f"clip {i}: no take <= {FIT_MAX_NATURAL_SEC}s with base_temp in {FIT_TEMPS}")
    MANIFEST.write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
    _log(f"fit: re-drew {len(fixed)} take(s): {fixed}")
    return fixed


def _apply_atempo(file: str, factor: float, backup_dir: Path) -> dict[str, Any]:
    """Pitch-preserving ffmpeg atempo on one cached take, from its pre-atempo backup (idempotent: re-runs never stack).

    The take keeps the same words and voice; only its tempo changes. The meta's `presynth_atempo` is multiplied so the
    audio stage treats the take as already stretched (no second stretch at fit time).
    """
    from scipy.io import wavfile

    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    row = next(r for r in man["rows"] if r["file"] == file)
    wav = CACHE_DIR / file
    meta_p = wav.with_suffix(".meta.json")
    backup_dir.mkdir(parents=True, exist_ok=True)
    for p in (wav, meta_p, wav.with_suffix(".vnorm")):
        bak = backup_dir / p.name
        if not bak.exists():
            shutil.copy2(p, bak)
    src = backup_dir / wav.name
    tmp = wav.with_name(wav.stem + ".tmp_atempo.wav")
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-af", f"atempo={factor:.3f}",
         "-c:a", "pcm_f32le", str(tmp)],
        check=True,
    )
    tmp.replace(wav)
    sr, x = wavfile.read(str(wav))
    new_dur = round(len(x) / float(sr), 3)
    meta = json.loads((backup_dir / meta_p.name).read_text(encoding="utf-8"))
    meta["presynth_atempo"] = round(float(meta.get("presynth_atempo", 1.0) or 1.0) * factor, 3)
    meta["atempo_fix"] = factor
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    row.update({"dur_sec": new_dur, "atempo_fix": factor})
    MANIFEST.write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
    _log(f"{file}: atempo {factor} -> {new_dur:.3f}s (presynth_atempo now {meta['presynth_atempo']})")
    return {"file": file, "dur_sec": new_dur, "atempo": factor}


def stage_atempo() -> list[dict[str, Any]]:
    """Strict-fit atempo for the two lines that overflow the audio stage: clip 13 (1.25x, lead-in trimmed at master) and clip 81 (1.06x)."""
    out = [_apply_atempo(CLIP13_FILE, CLIP13_ATEMPO, CLIP13_BACKUP_DIR)]
    out.append(_apply_atempo(CLIP81_FILE, CLIP81_ATEMPO, ATEMPO_BACKUP_DIR))
    return out


def stage_master() -> dict[str, Any]:
    from vidx.m05_audio.audio import measure_loudness, run_audio_pipeline

    install_patches()
    plan = _load_plan(NEW_PLAN_ID)
    rep = run_audio_pipeline(plan, PROJECT_DIR)
    produced = AUDIO_DIR / f"{NEW_PLAN_ID}_master.wav"
    if produced.exists():
        shutil.move(str(produced), str(MASTER_WAV))
    data = json.loads(rep.model_dump_json())
    data["master_audio_path"] = str(MASTER_WAV)
    (AUDIO_DIR / f"{NEW_PLAN_ID}_audio_report.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    m = measure_loudness(MASTER_WAV, target_lufs=MASTER_TARGET_LUFS)
    _log(f"master {MASTER_WAV.name}: I={m['input_i']:.2f} LUFS TP={m['input_tp']:.2f} dBTP dur={data.get('duration_sec')}s "
         f"engine={data.get('tts_engine')} auto_vo={data.get('auto_vo_segments')}")
    return {"integrated_lufs": m["input_i"], "true_peak_dbtp": m["input_tp"], "duration_sec": data.get("duration_sec")}


def stage_remux() -> Path:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(SRC_MP4), "-i", str(MASTER_WAV),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", "-movflags", "+faststart",
        str(OUT_MP4),
    ]
    subprocess.run(cmd, check=True)
    _log(f"remuxed {OUT_MP4}")
    return OUT_MP4


def stage_verify() -> Any:
    from vidx.core.schemas import RenderOutput
    from vidx.m07_verify.verify import run_verify_pipeline

    plan = _load_plan(NEW_PLAN_ID)
    render = RenderOutput.model_validate_json(SRC_RENDER_JSON.read_text(encoding="utf-8"))
    render = render.model_copy(update={"plan_id": NEW_PLAN_ID, "video_path": str(OUT_MP4)})
    rep = run_verify_pipeline(plan, render, PROJECT_DIR)
    _log(f"verify passed={rep.passed} delta={rep.duration_delta_sec}s lufs={rep.integrated_lufs} "
         f"tp={rep.true_peak_dbtp} defects={rep.defects}")
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default="vo,fit,master,remux,verify")
    args = ap.parse_args(argv)
    wanted = [s.strip() for s in args.stages.split(",") if s.strip()]
    if "vo" in wanted:
        stage_vo()
    if "fit" in wanted:
        stage_fit()
    if "atempo" in wanted or "clip13" in wanted:
        stage_atempo()
    if "master" in wanted:
        stage_master()
    if "remux" in wanted:
        stage_remux()
    if "verify" in wanted:
        stage_verify()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
