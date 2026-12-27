#!/usr/bin/env python3
"""Vantage LinkedIn technical video: assembly (plan.yaml is the source of truth).

Reuses the MomentIQ base module (build_promo_v3.py) for ffmpeg helpers, the Qwen3 voice call, shot rendering, the
title-segment mapper, the -14 LUFS two-pass master and the font helper. Overrides voice routing, the timeline (from plan
groups), the Vids shot filter, the caption layer and QA.

Stages (repo venv, never `uv run`; paid keys are stripped by bp.zero_cost_env):

    build_vantage_linkedin.py preflight            # build/preflight.json
    build_vantage_linkedin.py facts                # recount every facts[].recheck in the Vantage repo (read-only)
    build_vantage_linkedin.py voice                # 29 lines, Vishnu emotion refs, read-back >= 0.90, -18 LUFS
    build_vantage_linkedin.py build [--dry-run]    # build/clean_16x9.mp4 + build/timeline.json
    build_vantage_linkedin.py captions             # 16:9 + 4:5 outputs, out/vantage_linkedin.srt
    build_vantage_linkedin.py qa                   # out/qa_report.json + contact sheets
    build_vantage_linkedin.py all                  # preflight facts voice build captions qa

--stub: until the browser tasks deliver, build against placeholder Flow and Vids sources kept in build/stubs/. Stub
outputs go to build/stub_out/ and the 16:9 sheet to brain/vantage_video_stub_contact_sheet.jpg. A stub build is never
final_ready, and `out/` is never written in stub mode. A real build refuses to run while a Flow or Vids source is missing.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
VIDX = HERE.parent.parent
# Review contact sheets: MOMENTIQ_REVIEW_DIR if set, else the author's local review folder when it exists, else ./out
# (so a fresh clone on another machine never writes outside the repo).
_AUTHOR_REVIEW_DIR = Path("/Users/vishnunarayanvenugopal/.gemini/antigravity/brain/f941d749-6962-4201-92f4-a667eb5ba12a")
BRAIN = (Path(os.environ["MOMENTIQ_REVIEW_DIR"]).expanduser() if os.environ.get("MOMENTIQ_REVIEW_DIR")
         else _AUTHOR_REVIEW_DIR if _AUTHOR_REVIEW_DIR.is_dir() else HERE / "out")
class PlanLoader(yaml.SafeLoader):
    """YAML 1.2 booleans only. PyYAML's default YAML 1.1 reads the plan's `off:` key as False."""


PlanLoader.yaml_implicit_resolvers = {
    k: [r for r in v if r[0] != "tag:yaml.org,2002:bool"] for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
PlanLoader.add_implicit_resolver("tag:yaml.org,2002:bool", re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF"))
PLAN = yaml.load((HERE / "plan.yaml").read_text(encoding="utf-8"), Loader=PlanLoader)
VANTAGE = Path(os.environ.get("VANTAGE_REPO") or PLAN["meta"]["vantage_repo"]).expanduser()  # env override for other machines

# Base module by path (its directory has no package).
_spec = importlib.util.spec_from_file_location("build_promo_v3_base", VIDX / "projects" / "momentiq_tech_explainer" / "build_promo_v3.py")
bp = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(bp)

BUILD = HERE / "build"
WORK = BUILD / "work"
SHOTS = BUILD / "shots"
STUBS = BUILD / "stubs"
CARDS = HERE / "cards"
VO_CACHE = BUILD / "vo_cache"
VO_FINAL = BUILD / "vo_final"
MANIFEST = BUILD / "voice_manifest.json"
FINALIZE = BUILD / "voice_finalize.json"
TIMELINE = BUILD / "timeline.json"
CAPTIONS_JSON = BUILD / "captions.json"
STUB_OUT = BUILD / "stub_out"
FINAL_OUT = HERE / "out"

FPS = 30
W, H = 1920, 1080
GAP = PLAN["voice"]["gap_sec"]
FADE = 0.025
CLARITY_MIN = PLAN["voice"]["clarity_min"]
REF_DIR = Path(PLAN["voice"]["refs_dir"])
REF_SET_LABEL = "vishnu_4emo_icl"
WHISPER = "mlx-community/whisper-large-v3-turbo"
DUR_LO, DUR_HI = PLAN["qa"]["duration_window_sec"]
MAX_SLOW = 0.94   # fit / designed speed must stay >= 0.94 (6 % cap)

LINES = PLAN["lines"]
LINE_TEXT = {l["id"]: l["text"] for l in LINES}
LINE_TTS = [(l["id"], l.get("say") or l["text"]) for l in LINES]
REF_FOR = {l["id"]: PLAN["voice"]["emotion_to_ref"][l["emotion"]] for l in LINES}
TRIM_ORDER = PLAN["voice"]["trim_order_if_over_165s"]
STUB = False  # set from --stub in main()


def log(msg: str) -> None:
    print(msg, flush=True)


def out_dir() -> Path:
    return STUB_OUT if STUB else FINAL_OUT


def out_paths() -> dict[str, Path]:
    d = out_dir()
    return dict(m169=d / "vantage_linkedin_16x9_1080p.mp4", m45=d / "vantage_linkedin_4x5_1080x1350.mp4",
                srt=d / "vantage_linkedin.srt", qa=d / "qa_report.json")


def sheet_paths() -> dict[str, Path]:
    if STUB:
        return dict(s169=BRAIN / "vantage_video_stub_contact_sheet.jpg", s45=STUB_OUT / "vantage_video_stub_4x5_contact_sheet.jpg",
                    vids=STUB_OUT / "vantage_video_stub_vids_contact_sheet.jpg")
    return dict(s169=BRAIN / "vantage_linkedin_contact_sheet.jpg", s45=BRAIN / "vantage_linkedin_4x5_contact_sheet.jpg",
                vids=BUILD / "vids_contact_sheet.jpg")


# ======================================================================================================================
# Preflight and facts
# ======================================================================================================================
def stage_preflight() -> dict[str, Any]:
    checks: dict[str, Any] = {}
    checks["free_gib"] = round(bp.free_gib(), 2)
    checks["disk_ok"] = bp.free_gib() >= 12.0
    for mod in ("yaml", "PIL", "numpy", "scipy", "mlx_whisper"):
        try:
            __import__(mod)
            checks[f"import_{mod}"] = True
        except Exception as e:  # noqa: BLE001
            checks[f"import_{mod}"] = f"missing: {e}"
    checks["refs"] = {k: (REF_DIR / f"{k}.wav").exists() for k in sorted(set(REF_FOR.values()))}
    music = Path(PLAN["audio"]["music"]["primary"])
    checks["music_primary"] = music.exists()
    checks["music_fallback"] = Path(PLAN["audio"]["music"]["fallback"]).exists()
    lic = json.loads(Path(PLAN["audio"]["music"]["license_file"]).read_text(encoding="utf-8"))
    entry = [e for e in (lic if isinstance(lic, list) else lic.get("tracks", [])) if "signal_to_noise" in json.dumps(e)]
    checks["music_license"] = [e.get("license") for e in entry][:1]
    checks["vantage_readable"] = (VANTAGE / "README.md").exists() and (VANTAGE / "apps" / "health-web" / "src" / "blocks.json").exists()
    checks["ffmpeg"] = shutil.which("ffmpeg") is not None
    ok = all([checks["disk_ok"], checks["music_primary"] or checks["music_fallback"], checks["vantage_readable"], checks["ffmpeg"],
              all(checks["refs"].values())] + [v is True for k, v in checks.items() if k.startswith("import_")])
    checks["pass"] = bool(ok)
    BUILD.mkdir(exist_ok=True)
    (BUILD / "preflight.json").write_text(json.dumps(checks, indent=1, ensure_ascii=False))
    log(json.dumps(checks, indent=1, ensure_ascii=False))
    if not ok:
        raise SystemExit("preflight FAILED")
    return checks


def stage_facts() -> dict[str, Any]:
    rows, bad = [], []
    for f in PLAN["facts"]:
        rc = f.get("recheck")
        if not rc:
            continue
        kind = rc["kind"]
        if kind == "count_regex":
            got = len(re.findall(rc["regex"], (VANTAGE / rc["file"]).read_text(encoding="utf-8")))
            ok = got == rc["expect"]
            want = rc["expect"]
        elif kind == "json_path":
            cur: Any = json.loads((VANTAGE / rc["file"]).read_text(encoding="utf-8"))
            for part in rc["path"].split("."):
                cur = cur[part]
            got, want = cur, rc["expect"]
            ok = got == want
        elif kind == "json_len":
            got = len(json.loads((VANTAGE / rc["file"]).read_text(encoding="utf-8")))
            want = rc["expect"]
            ok = got == want
        elif kind == "count_glob":
            got = sum(1 for _ in (VANTAGE / rc["dir"]).glob(rc["glob"]))
            want = f">= {rc['expect_min']}"
            ok = got >= rc["expect_min"]
        else:
            raise SystemExit(f"unknown recheck kind {kind} for {f['id']}")
        rows.append(dict(id=f["id"], expect=want, found=got, ok=bool(ok)))
        if not ok:
            bad.append(f"{f['id']}: expected {want}, found {got}")
    BUILD.mkdir(exist_ok=True)
    (BUILD / "facts.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        log(f"  {r['id']}: expected {r['expect']} found {r['found']} {'ok' if r['ok'] else 'MISMATCH'}")
    if bad:
        raise SystemExit("facts recheck FAILED: " + "; ".join(bad))
    log(f"facts: {len(rows)} rechecks pass")
    return dict(rows=rows, pass_=True)


# ======================================================================================================================
# Stage: voice (Qwen3-TTS, Vishnu 4-emotion refs). Same engine path as build_promo_v3_vishnu.py.
# ======================================================================================================================
def _ensure_src() -> None:
    p = str(VIDX / "src")
    if p not in sys.path:
        sys.path.insert(0, p)


def stage_voice(only: list[str] | None = None) -> None:
    bp.disk_guard()
    removed = bp.zero_cost_env()
    log(f"zero-cost env: removed {removed or 'none'}; engine {bp.VOICE_ENV}; refs {REF_DIR.name}")
    _ensure_src()
    from vidx.m05_audio import storyteller_tts as tts  # noqa: WPS433

    current = {"key": ""}

    def _resolve_mood_reference(mood: str, ref_set: str) -> dict[str, Any]:
        canon = tts.canonical_mood(mood) or "midnight_campfire_intimacy"
        _, _, _, yt_refs = tts._active_yt_voice_profile()
        _, _, base_temp, min_wpm, max_wpm, eq_af = yt_refs.get(canon, yt_refs["midnight_campfire_intimacy"])
        key = current["key"]
        if not key:
            raise RuntimeError("reference bucket not set for this line")
        return {"wav": REF_DIR / f"{key}.wav", "ref_text": (REF_DIR / f"{key}.txt").read_text(encoding="utf-8").strip(),
                "base_temp": base_temp, "min_wpm": min_wpm, "max_wpm": max_wpm, "eq_af": eq_af, "ref_set": REF_SET_LABEL}

    tts._resolve_mood_reference = _resolve_mood_reference
    tts._resolve_voice_plan = lambda mood: (REF_SET_LABEL, 0.0)  # alpha 0: pure ICL with the Vishnu refs

    VO_CACHE.mkdir(parents=True, exist_ok=True)
    rows: dict[str, dict[str, Any]] = {}
    if MANIFEST.exists():
        rows = {r["id"]: r for r in json.loads(MANIFEST.read_text())["lines"]}
    for lid, text in LINE_TTS:
        if only and lid not in only:
            continue
        key = REF_FOR[lid]
        if lid in rows and Path(rows[lid]["wav"]).exists() and rows[lid]["text"] == text and rows[lid].get("ref_key") == key \
                and rows[lid].get("clarity_ratio", 0) >= CLARITY_MIN:
            log(f"{lid}: cached ({rows[lid]['dur']:.2f}s, clarity {rows[lid]['clarity_ratio']:.2f}, ref {key})")
            continue
        current["key"] = key
        best: dict[str, Any] | None = None
        for takes in ("3", "5", "7"):  # takes is in the cache digest: each round is a genuinely new synthesis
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
        if best["clarity_ratio"] < CLARITY_MIN:
            raise SystemExit(f"{lid}: read-back {best['clarity_ratio']:.2f} < {CLARITY_MIN} after 3 rounds (heard: {best['heard']!r})")
        rows[lid] = best
        MANIFEST.write_text(json.dumps({"engine_prefix": "qwen3_1.7b_vishnu_4emo_icl", "mood": bp.VOICE_MOOD, "env": bp.VOICE_ENV,
                                        "ref_set": REF_SET_LABEL, "refs": {k: f"{k}.wav" for k in sorted(set(REF_FOR.values()))},
                                        "lines": [rows[k] for k, _ in LINE_TTS if k in rows]}, indent=1))
        bp.disk_guard()
    tts.release_storyteller_tts_cache()
    log(f"voice synth: {len(rows)}/{len(LINE_TTS)} lines")
    if len(rows) != len(LINE_TTS):
        raise SystemExit(f"FAIL: {len(LINE_TTS) - len(rows)} line(s) still missing")
    finalize_voice()


def finalize_voice() -> dict[str, dict[str, Any]]:
    """Per line: trim to speech, -18.0 LUFS, 25 ms raised-cosine fades, 48 kHz mono."""
    import numpy as np
    from scipy.io import wavfile

    _ensure_src()
    from vidx.m05_audio.audio import measure_loudness

    man = json.loads(MANIFEST.read_text())
    rows = {r["id"]: r for r in man["lines"]}
    missing = [lid for lid, _ in LINE_TTS if lid not in rows]
    if missing:
        raise SystemExit(f"voice lines missing: {missing}")
    bad = [lid for lid, _ in LINE_TTS if rows[lid]["ref_key"] != REF_FOR[lid] or not str(rows[lid]["engine"]).startswith("qwen3")]
    if bad:
        raise SystemExit(f"voice routing does not match the plan for {bad}")
    VO_FINAL.mkdir(parents=True, exist_ok=True)
    trim_dir = WORK / "vo_trim"
    trim_dir.mkdir(parents=True, exist_ok=True)
    target = PLAN["voice"]["line_lufs"]
    final: dict[str, dict[str, Any]] = {}
    for lid, text in LINE_TTS:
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
        measured = float(measure_loudness(tmp, target_lufs=target)["input_i"])
        if not math.isfinite(measured) or measured <= -69.0:
            raise SystemExit(f"{lid}: line too quiet to normalize ({measured} LUFS)")
        gain_db = target - measured
        out = VO_FINAL / f"{lid}.wav"
        af = (f"volume={gain_db:.4f}dB,aresample=48000,afade=t=in:st=0:d={FADE}:curve=hsin,"
              f"afade=t=out:st={max(0.0, speech - FADE):.4f}:d={FADE}:curve=hsin,alimiter=limit=0.95:level=disabled")
        bp.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", tmp, "-af", af, "-ar", 48000, "-ac", 1, "-c:a", "pcm_s16le", out])
        post = float(measure_loudness(out, target_lufs=target)["input_i"])
        d = bp.probe(out)
        words = len(text.split())
        final[lid] = dict(wav=str(out), dur=d, ref_key=REF_FOR[lid], clarity=rows[lid]["clarity_ratio"], pre_lufs=round(measured, 2),
                          post_lufs=round(post, 2), wpm_out=round(words / d * 60.0, 1))
    worst = max(abs(f["post_lufs"] - target) for f in final.values())
    FINALIZE.write_text(json.dumps(final, indent=1))
    log(f"voice finalized: {len(final)} lines at {target} LUFS (worst |err| {worst:.2f} LU); "
        f"read-back min {min(f['clarity'] for f in final.values()):.2f}")
    return final


def load_final() -> dict[str, dict[str, Any]]:
    if not FINALIZE.exists():
        raise SystemExit("voice not finalized; run `voice` first")
    f = json.loads(FINALIZE.read_text())
    if any(lid not in f for lid, _ in LINE_TTS):
        raise SystemExit("voice_finalize.json is missing lines; run `voice`")
    return f


def estimated_final() -> dict[str, dict[str, Any]]:
    """Dry run only: duration estimated at 2.6 words per second."""
    return {lid: dict(wav="", dur=max(0.6, len(text.split()) / 2.6), clarity=None) for lid, text in LINE_TTS}


# ======================================================================================================================
# Stage: build. Source resolution (real or stub), timeline from plan groups, shot render, audio, clean master.
# ======================================================================================================================
def ensure_stub_flow(n: int) -> Path:
    p = STUBS / "flow" / f"scene_{n:02d}.mp4"
    if p.exists():
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    speed = 90 + 12 * n
    fc = ("color=c=0xF8FAFC:s=1920x1080:r=30:d=8[bg];"
          "color=c=0x5B4FD6:s=600x600:r=30:d=8,format=rgba[blk];"
          f"[bg][blk]overlay=x='mod(t*{speed},1320)':y=240:shortest=1,format=yuv420p[v]")
    bp.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-filter_complex", fc, "-map", "[v]", "-t", "8", *bp.VT, p])
    return p


def ensure_stub_vids() -> tuple[Path, Path]:
    export = STUBS / "vids_stub_export.mp4"
    mapf = STUBS / "vids_scene_map_stub.json"
    if export.exists() and mapf.exists():
        return export, mapf
    STUBS.mkdir(parents=True, exist_ok=True)
    bgs = ["0x0F172A", "0xF8FAFC", "0x0F172A", "0xF8FAFC", "0x0F172A"]
    fc = []
    for i, bg in enumerate(bgs):
        # temporal grain (amplitude 12) gives the frame-mean freeze detector real change on these flat cards; it
        # only affects the stub Vids export, never the real one
        fc.append(f"color=c={bg}:s=1920x1080:r=30:d=12[b{i}];color=c=0x5B4FD6:s=1400x80:r=30:d=12,format=rgba[m{i}];"
                  f"[b{i}][m{i}]overlay=x='mod(t*120,520)':y=420,noise=alls=12:allf=t,format=yuv420p[s{i}]")
    fc.append("".join(f"[s{i}]" for i in range(5)) + "concat=n=5:v=1:a=0[v]")
    bp.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-filter_complex", ";".join(fc), "-map", "[v]", "-t", "60", *bp.VT, export])
    ids = ["V1", "V2", "V3", "V4", "V5"]
    mapf.write_text(json.dumps({"export_file": str(export), "scenes": [{"id": v, "start": 12.0 * i, "end": 12.0 * (i + 1)} for i, v in enumerate(ids)],
                                "ui_notes": ["STUB: flat placeholder cards, not a Google Vids export"]}, indent=1))
    return export, mapf


def vids_source() -> tuple[Path, dict[str, dict[str, float]], str]:
    real = HERE / PLAN["vids"]["export_file"]
    real_map = HERE / PLAN["vids"]["scene_map_file"]
    if real.exists() and real_map.exists():
        label = "real"
    elif STUB:
        real, real_map = ensure_stub_vids()
        label = "stub"
    else:
        raise SystemExit(f"Vids export missing: {real} (browser task T2 not delivered). Use --stub for a stub build.")
    m = json.loads(real_map.read_text())
    return real, {s["id"]: dict(start=float(s["start"]), end=float(s["end"])) for s in m["scenes"]}, label


def flow_manifest() -> dict[int, str]:
    p = HERE / "flow_clips" / "flow_manifest.json"
    if not p.exists():
        return {}
    data = json.loads(p.read_text())
    return {int(s["scene"]): s["status"] for s in data.get("scenes", [])}


def resolve_flow(n: int, ss: float) -> tuple[Path, float, str]:
    subs = PLAN["flow"]["substitutions"]
    if flow_manifest().get(n) == "substituted":
        sub = subs[n]
        p, _, _ = resolve_flow(int(sub["use"]), float(sub["ss"]))
        return p, float(sub["ss"]), f"substituted->{sub['use']}"
    real = HERE / "flow_clips" / f"scene_{n:02d}.mp4"
    if real.exists():
        return real, ss, "real"
    if STUB:
        return ensure_stub_flow(n), ss, "stub"
    raise SystemExit(f"Flow clip missing: {real} (browser task T1 not delivered). Use --stub for a stub build.")


def parse_src(src: str) -> tuple[str, str]:
    kind, _, ref = src.partition(":")
    if kind == "flow" and ref.isdigit():
        return "veo", ref
    if kind == "vids" and ref:
        return "vids", ref
    raise SystemExit(f"unsupported shot source {src!r}")


def build_timeline(final: dict[str, dict[str, Any]], drop: set[str]) -> dict[str, Any]:
    beat = {lid: float(final[lid]["dur"]) + GAP for lid in final}
    groups: list[dict[str, Any]] = []
    voice_start: dict[str, float] = {}
    t = 0.0
    for g in PLAN["groups"]:
        lines = g.get("lines", [])
        if any(l in drop for l in lines):
            continue
        gp: dict[str, Any] = dict(id=g["id"], lines=lines, pre=float(g.get("pre", 0.0)), post=float(g.get("post", 0.0)), t0=t, shots=[])
        tt = t + gp["pre"]
        for lid in lines:
            voice_start[lid] = tt
            tt += beat[lid]
        gp["frames"] = int(round(((tt - t) + gp["post"]) * FPS))
        gp["dur"] = gp["frames"] / FPS
        shots: list[dict[str, Any]] = []
        for s in g["shots"]:
            kind, ref = parse_src(s["src"])
            fx = s.get("fixed")
            sh: dict[str, Any] = dict(kind=kind, ss=float(s.get("ss", 0.0)), speed=float(s.get("speed", 1.0)), w=float(s.get("w", 1.0)),
                                      fixed=None if fx is None else (beat[fx] if isinstance(fx, str) else float(fx)),
                                      overlay=s.get("overlay"), cont=bool(s.get("cont")), zoom=bool(s.get("zoom")), group=g["id"])
            if kind == "veo":
                n = int(ref)
                sh.update(flow_n=n, tag=f"flow{n:02d}")
            else:
                sh.update(vids_id=ref, tag=f"vids{ref}")
            shots.append(sh)
        fixed_total = sum(s["fixed"] or 0.0 for s in shots)
        rest = gp["dur"] - fixed_total
        wsum = sum(s["w"] for s in shots if s["fixed"] is None)
        for s in shots:
            if s["fixed"] is None:
                s["_len"] = rest * s["w"] / wsum if wsum else 0.0
            else:
                s["_len"] = s["fixed"]
        fr = [int(round(s["_len"] * FPS)) for s in shots]
        if fr:
            fr[-1] += gp["frames"] - sum(fr)
        st = gp["t0"]
        for s, f in zip(shots, fr):
            s["frames"], s["t0"], s["dur"] = f, st, f / FPS
            st += f / FPS
            del s["_len"]
        for i, s in enumerate(shots):
            if s["cont"] and i > 0:
                prev = shots[i - 1]
                s["ss"] = prev["ss"] + prev["dur"] * prev["speed"]
        gp["shots"] = shots
        groups.append(gp)
        t += gp["dur"]
    return dict(groups=groups, voice_start=voice_start, total=t, beat=beat, dropped=sorted(drop))


def timeline_for(final: dict[str, dict[str, Any]]) -> dict[str, Any]:
    drop: set[str] = set()
    while True:
        tl = build_timeline(final, drop)
        if tl["total"] <= 165.0:
            break
        nxt = next((x for x in TRIM_ORDER if x not in drop), None)
        if nxt is None:
            break
        drop.add(nxt)
        log(f"trim: total {tl['total']:.2f}s > 165 s, dropping {nxt}")
    return tl


def attach_sources(tl: dict[str, Any]) -> dict[str, str]:
    vid_path, vmap, vid_label = vids_source()
    labels: dict[str, str] = {}
    for g in tl["groups"]:
        for s in g["shots"]:
            if s["kind"] == "veo":
                p, ss, label = resolve_flow(s["flow_n"], s["ss"])
                s["src"], s["ss"], s["src_label"] = p, ss, label
                labels[f"flow{s['flow_n']:02d}"] = label
            else:
                s["src"], s["src_label"] = vid_path, vid_label
                s["scene_start"] = vmap[s["vids_id"]]["start"]
                labels[f"vids{s['vids_id']}"] = vid_label
    tl["vids_map"] = vmap
    return labels


def check_flow_source(path: Path, n: int) -> None:
    info = json.loads(bp.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width:format=duration",
                              "-of", "json", path]).stdout)
    dur, width = float(info["format"]["duration"]), int(info["streams"][0]["width"])
    if dur < 7.5 or width < 1280:
        raise SystemExit(f"Flow scene {n:02d}: {dur:.2f}s, {width}px wide (need >= 7.5 s and >= 1280 px)")
    floor = 22 if n == 13 else 40
    for t in (2.0, 6.0):
        m = frame_mean_luma(path, t)
        if m <= floor:
            raise SystemExit(f"Flow scene {n:02d}: mean luma {m:.1f} at {t}s (need > {floor})")


def frame_mean_luma(path: Path, t: float) -> float:
    from PIL import Image, ImageStat
    tmp = WORK / "luma_probe.png"
    bp.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", path, "-frames:v", 1, tmp])
    return float(ImageStat.Stat(Image.open(tmp).convert("L")).mean[0])


def check_vids_source(path: Path, vmap: dict[str, dict[str, float]]) -> None:
    info = json.loads(bp.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:format=duration",
                              "-of", "json", path]).stdout)
    w, h, dur = int(info["streams"][0]["width"]), int(info["streams"][0]["height"]), float(info["format"]["duration"])
    if (w, h) != (1920, 1080) or not (58.0 <= dur <= 62.0):
        raise SystemExit(f"Vids export {w}x{h} {dur:.2f}s (need 1920x1080, 58-62 s)")
    for sid, sc in vmap.items():
        b = sc["start"]
        if b <= 0.0:
            continue
        diff = abs(frame_mean_luma(path, b + 0.75) - frame_mean_luma(path, b - 0.75))
        if diff <= 60:
            raise SystemExit(f"Vids boundary before {sid}: luma step {diff:.1f} (need > 60)")


def overlay_entries(tl: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for g in tl["groups"]:
        for s in g["shots"]:
            ov = s.get("overlay")
            if not ov:
                continue
            a = s["t0"] + float(ov["off"])
            b = min(a + float(ov["dur"]), s["t0"] + s["dur"])
            if ov["id"] == "EC01":
                b = tl["total"]
            png = CARDS / "png" / f"{ov['id']}.png"
            if not png.exists():
                raise SystemExit(f"card missing: {png} (run render_cards.py)")
            out.append(dict(group=g["id"], id=ov["id"], png=png, a=round(a, 3), b=round(b, 3), text=card_text(ov["id"]),
                            words=len(card_text(ov["id"]).split())))
    return out


def card_text(cid: str) -> str:
    ov = PLAN["overlays"]
    for t in ov["titles"]:
        if t["id"] == cid:
            return " ".join(str(t.get(k, "")) for k in ("kicker", "text", "sub") if t.get(k))
    for c in ov["proof_cards"]:
        if c["id"] == cid:
            parts = [c.get("path_chip", "")] + list(c.get("show", [])) + [c.get("caption", "")]
            return " ".join(p for p in parts if p)
    for step in ov["diagram"]["steps"]:
        if step["id"] == cid:
            items = [x for nd in step.get("nodes", []) + step.get("adds", []) for x in nd["items"]]
            return " ".join(items + [step.get("footnote", "")])
    if cid == "EC01":
        return "Vantage Code knows shapes. Data knows subjects. github.com/vishnunarayanvenugopal/Vantage"
    raise SystemExit(f"unknown overlay {cid}")


def render_vids_shot(s: dict[str, Any], out: Path) -> None:
    n = s["frames"]
    dur = n / FPS
    start = s["scene_start"] + s["ss"]
    vf = (f"fps={FPS},scale=3840:2160:flags=lanczos,zoompan=z='1+0.03*on/{n}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
          f"d=1:s={W}x{H}:fps={FPS},setsar=1,format=yuv420p")
    bp.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur + 0.2:.3f}", "-i", s["src"], "-vf", vf,
            "-frames:v", n, *bp.VT, out], timeout=900)


def fit_flow(s: dict[str, Any]) -> None:
    avail = bp.probe(s["src"])
    dur = s["frames"] / FPS
    sp = s["speed"]
    if s["ss"] + dur * sp > avail + 0.05:
        fit = (avail - s["ss"] - 0.06) / dur
        rel = fit / sp
        if rel < MAX_SLOW:
            raise SystemExit(f"{s['tag']}: needs {dur:.2f}s at speed {sp:.2f} from a {avail:.2f}s source; fit needs {fit:.3f} "
                             f"({(1 - rel) * 100:.1f} % extra slowdown, cap 6 %)")
        s["speed"] = round(min(sp, fit), 4)
        log(f"  fit {s['tag']}: {dur:.2f}s from {avail:.2f}s source -> speed {sp:.3f} -> {s['speed']:.4f}")


def render_shots(tl: dict[str, Any], overlays: list[dict[str, Any]]) -> None:
    SHOTS.mkdir(parents=True, exist_ok=True)
    for old in SHOTS.glob("*.mp4"):
        old.unlink()
    segs = bp.title_segments(tl, overlays)
    files: list[Path] = []
    i = 0
    for g in tl["groups"]:
        for s in g["shots"]:
            i += 1
            out = SHOTS / f"{i:03d}_{g['id']}_{s['tag']}.mp4"
            bp.disk_guard()
            if s["kind"] == "veo":
                fit_flow(s)
                s["kind"] = "veo"
                bp.render_shot(dict(s, kind="veo"), out, segs.get(i))
            else:
                render_vids_shot(s, out)
            files.append(out)
            log(f"  shot {i:02d} {g['id']:4} {s['tag']:8} {s['src_label']:6} t0={s['t0']:7.2f} dur={s['dur']:5.2f}" + ("  +card" if i in segs else ""))
    (BUILD / "shots.txt").write_text("".join(f"file '{p}'\n" for p in files))


def build_audio(tl: dict[str, Any], final: dict[str, dict[str, Any]]) -> Path:
    total = tl["total"]
    A = WORK / "audio"
    A.mkdir(parents=True, exist_ok=True)
    active = [lid for lid, _ in LINE_TTS if lid in tl["voice_start"]]
    args: list[Any] = []
    parts: list[str] = []
    for i, lid in enumerate(active):
        args += ["-i", final[lid]["wav"]]
        ms = int(round(tl["voice_start"][lid] * 1000))
        parts.append(f"[{i}:a]aformat=sample_fmts=fltp:channel_layouts=mono,adelay={ms}|{ms}[d{i}]")
    n = len(active)
    parts.append("".join(f"[d{i}]" for i in range(n)) + f"amix=inputs={n}:normalize=0:dropout_transition=0,apad=whole_dur={total:.3f},atrim=0:{total:.3f}[vo]")
    voice = A / "voice_bus.wav"
    bp.run(["ffmpeg", "-nostdin", "-y", "-v", "error", *args, "-filter_complex", ";".join(parts), "-map", "[vo]", "-ar", 48000, "-c:a", "pcm_s16le", voice])
    v_lufs, _ = bp.lufs_of(voice)

    mus = PLAN["audio"]["music"]
    music = Path(mus["primary"]) if Path(mus["primary"]).exists() else Path(mus["fallback"])
    raw = A / "music_raw.wav"
    bp.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-ss", f"{mus['start_offset_sec']}", "-i", music, "-af",
            f"aloop=loop=-1:size=2147483647,atrim=0:{total:.3f},aformat=sample_fmts=fltp:channel_layouts=stereo", "-ar", 48000, "-c:a", "pcm_s16le", raw])
    m_lufs, _ = bp.lufs_of(raw)
    gain = (v_lufs + mus["level_under_voice_lu"]) - m_lufs
    g7 = next(g for g in tl["groups"] if g["id"] == "g07")["t0"]
    g28 = next(g for g in tl["groups"] if g["id"] == "g28")["t0"]
    a1, b1 = g7, g7 + 3.7
    swell = (f"if(between(t,{a1:.3f},{b1:.3f}),1+0.585*min(1,(t-{a1:.3f})/1.2)*min(1,({b1:.3f}-t)/1.2),"
             f"if(gte(t,{g28:.3f}),1+0.585*min(1,(t-{g28:.3f})/1.2),1))")
    cue = A / "music_cue.wav"
    bp.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", raw, "-af",
            f"volume={gain:.3f}dB,volume='{swell}':eval=frame,afade=t=in:d={mus['fade_in_sec']},"
            f"afade=t=out:st={total - mus['fade_out_sec']:.3f}:d={mus['fade_out_sec']}", "-ar", 48000, "-c:a", "pcm_s16le", cue])
    fc = ["[0:a]asplit=2[vkey][vmix]",
          "[1:a][vkey]sidechaincompress=threshold=0.018:ratio=7:attack=35:release=900:makeup=1:level_sc=1[duck]",
          "[vmix]pan=stereo|c0=c0|c1=c0[vst]",
          f"[duck][vst]amix=inputs=2:normalize=0:duration=longest,atrim=0:{total:.3f},asetpts=PTS-STARTPTS[mix]"]
    pre = A / "premaster.wav"
    bp.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", voice, "-i", cue, "-filter_complex", ";".join(fc), "-map", "[mix]",
            "-ar", 48000, "-ac", 2, "-c:a", "pcm_s16le", pre])
    r = subprocess.run(["ffmpeg", "-nostdin", "-nostats", "-i", str(pre), "-af", "loudnorm=I=-14.0:TP=-1.6:LRA=11:print_format=json", "-f", "null", "-"],
                       capture_output=True, text=True)
    m = json.loads(r.stderr[r.stderr.rfind("{"):r.stderr.rfind("}") + 1])
    ln = (f"loudnorm=I=-14.0:TP=-1.6:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}"
          f":measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
    master = A / "master.wav"
    bp.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", pre, "-af", f"{ln},alimiter=limit=0.84:level=disabled,afade=t=out:st={total - 1.6:.2f}:d=1.6",
            "-ar", 48000, "-c:a", "pcm_s16le", master])
    mi, mtp = bp.lufs_of(master)
    log(f"audio: voice bus {v_lufs:.2f} LUFS; music {music.name} gain {gain:+.2f} dB; master {mi:.2f} LUFS, peak {mtp:.2f} dBFS")
    (BUILD / "audio_report.json").write_text(json.dumps(dict(voice_bus_lufs=v_lufs, music=music.name, music_gain_db=round(gain, 2),
                                                             master_lufs=mi, master_peak_dbfs=mtp, lines_active=active), indent=1))
    return master


def stage_build(dry_run: bool = False) -> None:
    bp.disk_guard()
    removed = bp.zero_cost_env()
    log(f"zero-cost env: removed {removed or 'none'}; stub={STUB}")
    WORK.mkdir(parents=True, exist_ok=True)
    final = estimated_final() if dry_run else load_final()
    tl = timeline_for(final)
    if dry_run:
        for g in tl["groups"]:
            print(f"{g['id']} t0={g['t0']:7.2f} dur={g['dur']:6.2f} lines={','.join(g['lines'])}")
            for s in g["shots"]:
                print(f"    {s['tag']:8} t0={s['t0']:7.2f} dur={s['dur']:5.2f} speed={s['speed']} overlay={(s.get('overlay') or {}).get('id', '-')}")
        print(f"TOTAL {tl['total']:.2f} s (window {DUR_LO}-{DUR_HI}); dropped {tl['dropped']}")
        return
    labels = attach_sources(tl)
    stub_used = sorted(k for k, v in labels.items() if v == "stub")
    if stub_used:
        log(f"STUB SOURCES in this build: {stub_used}")
    flow_src = {}
    for g in tl["groups"]:
        for s in g["shots"]:
            if s["kind"] == "veo":
                flow_src.setdefault(s["flow_n"], s["src"])
    for n, p in sorted(flow_src.items()):
        check_flow_source(p, n)
    check_vids_source(vids_source()[0], tl["vids_map"])
    overlays = overlay_entries(tl)
    lint_overlays(overlays)
    log(f"timeline: total {tl['total']:.2f}s, groups {len(tl['groups'])}, shots {sum(len(g['shots']) for g in tl['groups'])}")
    render_shots(tl, overlays)
    master = build_audio(tl, final)
    clean = BUILD / "clean_16x9.mp4"
    bp.disk_guard()
    bp.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "concat", "-safe", 0, "-i", BUILD / "shots.txt", "-i", master, "-map", "0:v", "-map", "1:a",
            "-c:v", "copy", "-tag:v", "avc1", "-c:a", "aac", "-b:a", "256k", "-ar", 48000, "-movflags", "+faststart",
            "-t", f"{tl['total']:.3f}", clean])
    tl["stub_sources"] = stub_used
    tl["lines_active"] = [lid for lid, _ in LINE_TTS if lid in tl["voice_start"]]
    tl["overlays"] = [{k: (str(v) if k == "png" else v) for k, v in o.items()} for o in overlays]
    tl["voice"] = {lid: {k: v for k, v in final[lid].items() if k != "wav"} for lid in tl["lines_active"]}
    for g in tl["groups"]:
        for s in g["shots"]:
            s["src"] = str(s["src"])
    TIMELINE.write_text(json.dumps(tl, indent=1, default=str))
    shutil.rmtree(SHOTS, ignore_errors=True)
    log(f"clean master: {clean} ({clean.stat().st_size / 1e6:.1f} MB); total {tl['total']:.2f} s; free {bp.free_gib():.1f} GiB")


def banned_in(who: str, text: str) -> list[str]:
    """Banned substrings in one visible string. 'lego' is exempt only in PC03 (verbatim JSON key from the repo)."""
    exempt = PLAN["qa"]["banned_strings_exempt"]
    low = text.lower()
    return [b for b in PLAN["qa"]["banned_strings"] if b in low and who not in exempt.get(b, [])]


def lint_overlays(overlays: list[dict[str, Any]]) -> None:
    for o in overlays:
        hits = banned_in(o["id"], o["text"])
        if hits:
            raise SystemExit(f"banned string in {o['id']}: {hits}")
        limit = 12 if o["id"].startswith("T") else 45
        if o["words"] > limit:
            raise SystemExit(f"{o['id']} has {o['words']} words (max {limit})")


# ======================================================================================================================
# Stage: captions (Whisper word times per line WAV; chunking 3-7 words, <= 2 lines of 38 chars)
# ======================================================================================================================
SENT_END = re.compile(r"[.!?][\"”’)]*$")


def whisper_words(lid: str) -> list[dict[str, float]]:
    cache = WORK / "whisper_words.json"
    data = json.loads(cache.read_text()) if cache.exists() else {}
    if lid not in data:
        import mlx_whisper  # type: ignore[import-not-found]

        res = mlx_whisper.transcribe(str(VO_FINAL / f"{lid}.wav"), path_or_hf_repo=WHISPER, language="en", word_timestamps=True)
        words = []
        for seg in res.get("segments", []):
            for w in seg.get("words", []) or []:
                words.append(dict(word=str(w.get("word", "")).strip(), start=float(w["start"]), end=float(w["end"])))
        data[lid] = words
        cache.write_text(json.dumps(data))
    return data[lid]


def token_times(lid: str, tokens: list[str], dur: float) -> tuple[list[tuple[float, float]], str]:
    words = whisper_words(lid)
    if words and abs(len(words) - len(tokens)) <= 2:
        times = [(words[min(i, len(words) - 1)]["start"], words[min(i, len(words) - 1)]["end"]) for i in range(len(tokens))]
        return times, "whisper"
    total_chars = sum(len(t) + 1 for t in tokens)
    t, times = 0.0, []
    for tk in tokens:
        span = dur * (len(tk) + 1) / total_chars
        times.append((t, t + span))
        t += span
    return times, "proportional"


def wrap_lines(words: list[str], width: int) -> list[str] | None:
    lines, cur = [], ""
    for w in words:
        cand = w if not cur else f"{cur} {w}"
        if len(cand) <= width:
            cur = cand
        else:
            if not cur:
                return None
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def fits(words: list[str]) -> bool:
    if not 1 <= len(words) <= 7:
        return False
    ls = wrap_lines(words, 38)
    return ls is not None and len(ls) <= 2


def chunk_line(tokens: list[str]) -> list[list[int]]:
    """Partition the line's words into chunks of 3..7 words that fit two 38-char lines (lines under 3 words stay whole).

    Dynamic programme: each chunk costs 1, and a chunk that spans a sentence end costs 2 more, so sentences stay intact
    whenever the 3-word minimum allows. Falls back to greedy packing only if no legal partition exists."""
    n = len(tokens)
    ends = [bool(SENT_END.search(tk)) for tk in tokens]
    lo = min(3, n)
    inf = float("inf")
    best = [inf] * (n + 1)
    back: list[int] = [-1] * (n + 1)
    best[0] = 0.0
    for j in range(1, n + 1):
        for i in range(max(0, j - 7), j):
            if j - i < lo or best[i] == inf or not fits(tokens[i:j]):
                continue
            crossings = sum(1 for k in range(i, j - 1) if ends[k])
            cost = best[i] + 1 + 2 * crossings
            if cost < best[j]:
                best[j], back[j] = cost, i
    if best[n] < inf:
        out, j = [], n
        while j > 0:
            i = back[j]
            out.append(list(range(i, j)))
            j = i
        return out[::-1]
    return _greedy_chunks(tokens)


def _greedy_chunks(tokens: list[str]) -> list[list[int]]:
    sents: list[list[int]] = []
    cur: list[int] = []
    for i, tk in enumerate(tokens):
        cur.append(i)
        if SENT_END.search(tk):
            sents.append(cur)
            cur = []
    if cur:
        sents.append(cur)
    chunks: list[tuple[int, list[int]]] = []
    for si, snt in enumerate(sents):
        sub: list[int] = []
        for i in snt:
            cand = sub + [i]
            if sub and not fits([tokens[k] for k in cand]):
                chunks.append((si, sub))
                sub = [i]
            else:
                sub = cand
        if sub:
            chunks.append((si, sub))
    # Chunks shorter than 3 words merge into a neighbour in the same line (across sentence ends if it still fits).
    out = [c for _, c in chunks]
    changed = True
    while changed and len(out) > 1:
        changed = False
        for k, c in enumerate(out):
            if len(c) >= 3:
                continue
            if k > 0 and fits([tokens[i] for i in out[k - 1] + c]):
                out[k - 1] = out[k - 1] + c
                del out[k]
                changed = True
                break
            if k + 1 < len(out) and fits([tokens[i] for i in c + out[k + 1]]):
                out[k + 1] = c + out[k + 1]
                del out[k]
                changed = True
                break
    return out


def build_captions(tl: dict[str, Any], final: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    caps: list[dict[str, Any]] = []
    for lid, text in ((l["id"], l["text"]) for l in LINES):
        if lid not in tl["voice_start"]:
            continue
        tokens = text.split()
        vs = tl["voice_start"][lid]
        dur = float(final[lid]["dur"])
        times, how = token_times(lid, tokens, dur)
        for idx in chunk_line(tokens):
            caps.append(dict(line=lid, tokens=[tokens[i] for i in idx], start=vs + times[idx[0]][0], line_end=vs + dur,
                             method=how, lines=wrap_lines([tokens[i] for i in idx], 38)))
    for k, c in enumerate(caps):
        nxt = caps[k + 1] if k + 1 < len(caps) else None
        if nxt and nxt["line"] == c["line"]:
            end = nxt["start"]
        else:
            end = c["line_end"] + 0.15
        end = max(end, c["start"] + 0.7)
        if nxt:
            end = min(end, nxt["start"])
        c["end"] = end
    return caps


def srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def render_caption_169(lines: list[str], out: Path) -> None:
    from PIL import Image, ImageDraw
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    f = bp.font(46, "Semibold")
    d = ImageDraw.Draw(img)
    lh = 56
    tw = max(int(d.textlength(x, font=f)) for x in lines)
    pw, ph = tw + 64, lh * len(lines) + 28
    x0, y0 = W // 2 - pw // 2, 955 - ph // 2
    ImageDraw.Draw(img).rounded_rectangle((x0, y0, x0 + pw, y0 + ph), radius=22, fill=(15, 23, 42, 219))
    d = ImageDraw.Draw(img)
    for i, x in enumerate(lines):
        d.text((W // 2, y0 + 14 + lh * i + lh // 2), x, font=f, fill=(255, 255, 255, 255), anchor="mm")
    img.save(out)


def header_footer_45(img: Any) -> None:
    from PIL import ImageDraw
    d = ImageDraw.Draw(img)
    d.rectangle((56, 70, 64, 190), fill=(91, 79, 214, 255))
    t = PLAN["meta"]["working_title"]
    f = bp.font(60, "Semibold")
    while d.textlength(t, font=f) > 940 and f.size > 40:
        f = bp.font(f.size - 2, "Semibold")
    d.text((96, 92), t, font=f, fill=(255, 255, 255, 255))
    d.text((96, 166), "Vantage · the architecture, in about two and a half minutes", font=bp.font(30, "Medium"), fill=(148, 163, 184, 255))
    d.text((64, 1290), PLAN["meta"]["repo_url_display"], font=bp.font(34, "Regular"), fill=(148, 163, 184, 255), anchor="lm")


def render_caption_45(lines: list[str], out: Path) -> None:
    from PIL import Image, ImageDraw
    img = Image.new("RGBA", (1080, 1350), (0, 0, 0, 0))
    header_footer_45(img)
    d = ImageDraw.Draw(img)
    size = 60
    f = bp.font(size, "Semibold")
    widest = max(d.textlength(x, font=f) for x in lines)
    if widest > 980:
        size = max(40, int(60 * 980 / widest))
        f = bp.font(size, "Semibold")
    lh = int(size * 1.15)
    y0 = 1055 - (lh * len(lines)) // 2
    for i, x in enumerate(lines):
        d.text((540, y0 + lh * i + lh // 2), x, font=f, fill=(255, 255, 255, 255), anchor="mm")
    img.save(out)


def write_frame_sequence(entries: list[tuple[float, float, Path]], total_frames: int, blank: Path, seqdir: Path) -> None:
    """One hard-linked PNG per output frame. Exact frame count by construction (the concat demuxer rounds per entry)."""
    if seqdir.exists():
        shutil.rmtree(seqdir)
    seqdir.mkdir(parents=True)
    owner: list[Path] = [blank] * total_frames
    for st, en, png in entries:
        sf, ef = max(0, round(st * FPS)), min(total_frames, round(en * FPS))
        for f in range(sf, ef):
            owner[f] = png
    for f, png in enumerate(owner):
        os.link(png, seqdir / f"f{f:05d}.png")


def stage_captions() -> None:
    bp.disk_guard()
    bp.zero_cost_env()
    tl = json.loads(TIMELINE.read_text())
    final = load_final()
    clean = BUILD / "clean_16x9.mp4"
    if not clean.exists():
        raise SystemExit("clean master missing; run `build` first")
    caps = build_captions(tl, final)
    CAPTIONS_JSON.write_text(json.dumps(caps, indent=1, ensure_ascii=False))
    od = out_dir()
    od.mkdir(parents=True, exist_ok=True)
    paths = out_paths()
    total_frames = round(tl["total"] * FPS)
    cap_dir = WORK / "captions"
    if cap_dir.exists():
        shutil.rmtree(cap_dir)
    cap_dir.mkdir(parents=True)
    blank169 = cap_dir / "blank169.png"
    from PIL import Image
    Image.new("RGBA", (W, H), (0, 0, 0, 0)).save(blank169)
    blank45 = cap_dir / "blank45.png"
    b45 = Image.new("RGBA", (1080, 1350), (0, 0, 0, 0))
    header_footer_45(b45)
    b45.save(blank45)
    e169, e45 = [], []
    for k, c in enumerate(caps):
        t169 = cap_dir / f"c169_{k:03d}.png"
        t45 = cap_dir / f"c45_{k:03d}.png"
        render_caption_169(c["lines"], t169)
        render_caption_45(c["lines"], t45)
        e169.append((c["start"], c["end"], t169))
        e45.append((c["start"], c["end"], t45))
    write_frame_sequence(e169, total_frames, blank169, cap_dir / "seq169")
    write_frame_sequence(e45, total_frames, blank45, cap_dir / "seq45")
    mov169, mov45 = WORK / "captions_16x9.mov", WORK / "captions_4x5.mov"
    for seq, mov in ((cap_dir / "seq169", mov169), (cap_dir / "seq45", mov45)):
        try:
            bp.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-framerate", FPS, "-i", seq / "f%05d.png", "-frames:v", total_frames,
                    "-c:v", "qtrle", "-an", mov])
        except RuntimeError:
            bp.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-framerate", FPS, "-i", seq / "f%05d.png", "-frames:v", total_frames,
                    "-c:v", "png", "-an", mov])
    for mv in (mov169, mov45):
        d = bp.probe(mv)
        if abs(d - total_frames / FPS) > 1.0 / FPS + 1e-3:
            raise SystemExit(f"{mv.name} duration {d:.3f}s differs from timeline {total_frames / FPS:.3f}s")
    bp.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", clean, "-i", mov169, "-filter_complex",
            "[0:v][1:v]overlay=0:0:eof_action=pass,format=yuv420p[v]", "-map", "[v]", "-map", "0:a",
            "-c:v", "h264_videotoolbox", "-b:v", "12M", "-profile:v", "high", "-r", FPS, "-c:a", "copy", "-movflags", "+faststart", paths["m169"]])
    bp.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", clean, "-i", mov45, "-filter_complex",
            "[0:v]scale=1080:608,setsar=1,pad=1080:1350:0:250:color=0x0F172A[bg];[bg][1:v]overlay=0:0:eof_action=pass,format=yuv420p[v]",
            "-map", "[v]", "-map", "0:a", "-c:v", "h264_videotoolbox", "-b:v", "10M", "-profile:v", "high", "-r", FPS, "-c:a", "copy",
            "-movflags", "+faststart", paths["m45"]])
    srt = []
    for k, c in enumerate(caps, 1):
        srt.append(f"{k}\n{srt_time(c['start'])} --> {srt_time(c['end'])}\n" + "\n".join(c["lines"]) + "\n")
    paths["srt"].write_text("\n".join(srt), encoding="utf-8")
    log(f"captions: {len(caps)} chunks; methods {sorted({c['method'] for c in caps})}")
    log(f"wrote {paths['m169'].name}, {paths['m45'].name}, {paths['srt'].name} to {od}")


# ======================================================================================================================
# Stage: qa
# ======================================================================================================================
def ebu(path: Path) -> tuple[float, float]:
    r = subprocess.run(["ffmpeg", "-nostdin", "-nostats", "-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True)
    txt = r.stderr.split("Summary:")[-1]
    return float(re.search(r"I:\s+(-?[\d.]+) LUFS", txt).group(1)), float(re.search(r"True peak:\s+Peak:\s+(-?[\d.]+) dBFS", txt).group(1))


def stream_info(path: Path) -> dict[str, Any]:
    j = json.loads(bp.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels:format=duration",
                           "-of", "json", path]).stdout)
    v = next((s for s in j["streams"] if s["codec_type"] == "video"), {})
    a = next((s for s in j["streams"] if s["codec_type"] == "audio"), None)
    return dict(w=v.get("width"), h=v.get("height"), fps=v.get("r_frame_rate"), vcodec=v.get("codec_name"),
                acodec=a and a.get("codec_name"), sr=a and int(a["sample_rate"]), ch=a and a.get("channels"), dur=float(j["format"]["duration"]))


def detect(path: Path, vf: str) -> str:
    return subprocess.run(["ffmpeg", "-nostdin", "-nostats", "-i", str(path), "-vf", vf, "-an", "-f", "null", "-"], capture_output=True, text=True).stderr


def contact(video: Path, times: list[float], cols: int, tile: tuple[int, int], out: Path) -> None:
    from PIL import Image, ImageDraw
    rows = math.ceil(len(times) / cols)
    sheet = Image.new("RGB", (cols * tile[0], rows * tile[1]), (60, 60, 60))
    tmp = WORK / "sheet_tile.png"
    for k, t in enumerate(times):
        bp.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", video, "-frames:v", 1, "-vf", f"scale={tile[0]}:{tile[1]}", tmp])
        im = Image.open(tmp).convert("RGB")
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, 118, 22), fill=(0, 0, 0))
        d.text((6, 4), f"{int(t // 60)}:{t % 60:05.2f}", fill=(255, 255, 0), font=bp.font(15, "Semibold"))
        sheet.paste(im, ((k % cols) * tile[0], (k // cols) * tile[1]))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=88)


def stage_qa() -> dict[str, Any]:
    tl = json.loads(TIMELINE.read_text())
    final = load_final()
    paths = out_paths()
    clean = BUILD / "clean_16x9.mp4"
    caps = json.loads(CAPTIONS_JSON.read_text())
    rep: dict[str, Any] = dict(stub_build=STUB, stub_sources=tl.get("stub_sources", []))
    total = tl["total"]

    # --- outputs and format
    i16, i45 = stream_info(paths["m169"]), stream_info(paths["m45"])
    rep["format_16x9"], rep["format_4x5"] = i16, i45
    dur_ok = DUR_LO <= i16["dur"] <= DUR_HI and abs(i16["dur"] - total) <= 0.15
    fmt_ok = (i16["w"], i16["h"]) == (1920, 1080) and i16["fps"] == "30/1" and i16["vcodec"] == "h264" \
        and i16["acodec"] == "aac" and i16["sr"] == 48000 and i16["ch"] == 2
    fmt45_ok = (i45["w"], i45["h"]) == (1080, 1350) and i45["fps"] == "30/1" and i45["vcodec"] == "h264"

    # --- loudness, both outputs
    loud = {}
    for k in ("m169", "m45"):
        li, tp = ebu(paths[k])
        loud[k] = dict(lufs=li, tp=tp)
    rep["loudness"] = loud
    loud_ok = all(abs(v["lufs"] + 14.0) <= 0.5 and v["tp"] <= -1.5 for v in loud.values())

    # --- black and frozen (black on both outputs, freeze on the clean master)
    black = {k: re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", detect(paths[k], "blackdetect=d=0.04:pic_th=0.98:pix_th=0.10")) for k in ("m169", "m45")}
    frozen = re.findall(r"freeze_start: ([\d.]+)", detect(clean, "freezedetect=n=-55dB:d=0.5"))
    # The plan's navy #0F172A cards measure Y=16 (video black), so blackdetect flags the ink Vids scenes by design.
    # Only black runs lying wholly inside an ink Vids card window are exempt; any other black run fails.
    ink_ids = {sc["id"] for sc in PLAN["vids"]["scenes"] if sc["background"] == "ink"}
    ink_windows = [(s["t0"], s["t0"] + s["dur"]) for g in tl["groups"] for s in g["shots"] if s["kind"] == "vids" and s["vids_id"] in ink_ids]
    exempt, unexpected = {}, {}
    for k, runs in black.items():
        exempt[k] = [r for r in runs if any(float(r[0]) >= w0 - 0.1 and float(r[1]) <= w1 + 0.1 for w0, w1 in ink_windows)]
        unexpected[k] = [r for r in runs if r not in exempt[k]]
    rep["black_segments"], rep["frozen_segments"] = black, frozen
    rep["black_on_ink_cards_exempt"], rep["black_unexpected"] = exempt, unexpected
    black_ok = not any(unexpected.values())
    frozen_ok = not frozen

    # --- placeholder / banned / secret patterns on every visible string and the SRT
    vis = visible_strings()
    srt_text = paths["srt"].read_text(encoding="utf-8")
    hits = [(w, s, banned_in(w, s)) for w, s in vis if banned_in(w, s)]
    hits += [("srt", srt_text, banned_in("srt", srt_text))] if banned_in("srt", srt_text) else []
    secret_hits = []
    for pat in PLAN["qa"]["secret_patterns"]:
        for w, s in vis + [("srt", srt_text)]:
            if re.search(pat, s):
                secret_hits.append((w, pat))
    rep["placeholder_hits"], rep["secret_hits"] = hits, secret_hits
    ph_ok = not hits and not secret_hits

    # --- captions: <= 2 lines of 38 chars; every spoken word in exactly one chunk; chunk length 3..7 words
    cap_bad = []
    for c in caps:
        if not c["lines"] or len(c["lines"]) > 2 or any(len(x) > 38 for x in c["lines"]):
            cap_bad.append(c["tokens"])
    coverage_ok = True
    for lid in tl["lines_active"]:
        orig = LINE_TEXT[lid].split()
        got = [t for c in caps if c["line"] == lid for t in c["tokens"]]
        if got != orig:
            coverage_ok = False
    short = [c["tokens"] for c in caps if len(c["tokens"]) < 3 and len(c["tokens"]) < len(LINE_TEXT[c["line"]].split())]
    rep["captions"] = dict(chunks=len(caps), line_violations=cap_bad, short_chunks=short, methods=sorted({c["method"] for c in caps}))
    cap_ok = not cap_bad and coverage_ok and not short

    # --- voice
    missing_lines = {l for l, _ in LINE_TTS} - set(tl["lines_active"])
    lines_ok_n = missing_lines <= set(TRIM_ORDER)
    readback = [final[lid]["clarity"] for lid in tl["lines_active"]]
    lufs_err = max(abs(final[lid]["post_lufs"] + 18.0) for lid in tl["lines_active"])
    refs_used = sorted({final[lid]["ref_key"] for lid in tl["lines_active"]})
    mix_wav = WORK / "final_mix_check.wav"
    bp.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", paths["m169"], "-vn", "-ac", 1, "-ar", 16000, mix_wav])
    import mlx_whisper  # type: ignore[import-not-found]
    heard = str(mlx_whisper.transcribe(str(mix_wav), path_or_hf_repo=WHISPER, language="en").get("text", ""))
    exp = " ".join(dict(LINE_TTS)[lid] for lid in tl["lines_active"]).replace("Moment I Q", "MomentIQ")
    have = set(bp.norm_words(heard))
    exp_w = [w for w in bp.norm_words(exp) if len(w) >= 3 and w not in {"and", "the"}]
    hit = sum(1 for e in exp_w if e in have or any(h.startswith(e[:4]) or e.startswith(h[:4]) for h in have if len(h) >= 4 and len(e) >= 4))
    mix_rb = round(hit / len(exp_w), 3) if exp_w else 0.0
    rep["voice"] = dict(lines=len(tl["lines_active"]), refs_used=refs_used, min_readback=round(min(readback), 3),
                        line_lufs_worst_err=round(lufs_err, 2), final_mix_readback=mix_rb)
    voice_ok = min(readback) >= 0.90 and lufs_err <= 0.5 and mix_rb >= 0.92 and len(refs_used) == 3 and lines_ok_n

    # --- sources used: every Flow scene and every Vids scene
    trimmed = set(tl.get("dropped", []))
    used_flow = {s["flow_n"] for g in tl["groups"] for s in g["shots"] if s["kind"] == "veo"}
    all_flow = set(range(1, 21))
    only_trimmed = set()
    for g in PLAN["groups"]:
        if any(l in trimmed for l in g.get("lines", [])):
            for s in g["shots"]:
                if s["src"].startswith("flow:"):
                    only_trimmed.add(int(s["src"].split(":")[1]))
    kept_flow_elsewhere = {int(s["src"].split(":")[1]) for g in PLAN["groups"] if not any(l in trimmed for l in g.get("lines", []))
                           for s in g["shots"] if s["src"].startswith("flow:")}
    flow_expected = all_flow - (only_trimmed - kept_flow_elsewhere)
    used_vids = {s["vids_id"] for g in tl["groups"] for s in g["shots"] if s["kind"] == "vids"}
    vids_expected = {f"V{i}" for i in range(1, 6)} - ({"V4"} if "L18" in trimmed else set())
    sources_ok = flow_expected <= used_flow and vids_expected <= used_vids
    rep["sources"] = dict(flow_used=sorted(used_flow), vids_used=sorted(used_vids), flow_missing=sorted(flow_expected - used_flow))

    # --- cards provenance (lint runs inside render_cards.py before drawing; here: every card file is present)
    cards_ok = all((CARDS / "png" / f"{i}.png").exists() for i in ["T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08", "T09", "T10",
                                                                    "PC01", "PC02", "PC03", "PC04", "PC05", "PC06", "PC07", "PC08", "PC09", "PC10", "PC11",
                                                                    "AD01a", "AD01b", "EC01"])
    # --- facts recheck (fresh run against the Vantage tree)
    facts_ok = stage_facts()["pass_"]

    checks = dict(duration=dur_ok, format_16x9=fmt_ok, format_4x5=fmt45_ok, loudness=loud_ok, black=black_ok, frozen=frozen_ok,
                  placeholders_and_secrets=ph_ok, captions=cap_ok, voice=voice_ok, sources=sources_ok, cards_present=cards_ok, facts=facts_ok)
    rep["checks"] = checks
    rep["duration_sec"] = round(i16["dur"], 3)
    rep["timeline_total_sec"] = round(total, 3)
    rep["final_ready"] = bool(all(checks.values()) and not tl.get("stub_sources"))
    rep["pass"] = bool(all(checks.values()))
    paths["qa"].parent.mkdir(parents=True, exist_ok=True)
    paths["qa"].write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str))

    # --- contact sheets
    sh = sheet_paths()
    dur = i16["dur"]
    contact(paths["m169"], [dur * (k + 0.5) / 16 for k in range(16)], 4, (480, 270), sh["s169"])
    contact(paths["m45"], [dur * (k + 0.5) / 12 for k in range(12)], 4, (270, 338), sh["s45"])
    vids_path = vids_source()[0]
    vmap = tl["vids_map"]
    contact(vids_path, [vmap[v]["start"] + 6.0 for v in ["V1", "V2", "V3", "V4", "V5"]], 5, (384, 216), sh["vids"])
    log(json.dumps(rep["checks"], indent=1))
    log(f"QA {'PASS' if rep['pass'] else 'FAIL'}; final_ready={rep['final_ready']}; report -> {paths['qa']}")
    log(f"contact sheets: {sh['s169']} | {sh['s45']} | {sh['vids']}")
    return rep


def visible_strings() -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    ov = PLAN["overlays"]
    for t in ov["titles"]:
        for k in ("kicker", "text", "sub"):
            if t.get(k):
                items.append((t["id"], str(t[k])))
    for c in ov["proof_cards"]:
        for x in list(c.get("show", [])) + [c.get("caption", ""), c.get("path_chip", "")]:
            if x:
                items.append((c["id"], str(x)))
    for step in ov["diagram"]["steps"]:
        for nd in step.get("nodes", []) + step.get("adds", []):
            for x in nd["items"]:
                items.append((step["id"], x))
    items.append((ov["diagram"]["id"], ov["diagram"]["steps"][-1].get("footnote", "")))
    for x in ["Vantage", "Code knows shapes. Data knows subjects.", PLAN["meta"]["repo_url_display"],
              "Voice: my own, cloned locally · Visuals: Google Flow + Google Vids · Music: see post"]:
        items.append((ov["end_card"]["id"], x))
    for lid, text in ((l["id"], l["text"]) for l in LINES):
        items.append((lid, text))
    for sc in PLAN["vids"]["scenes"]:
        for c in sc["copy"]:
            items.append((sc["id"], c["text"]))
    return [(w, s) for w, s in items if s]


# ======================================================================================================================
def main() -> None:
    global STUB
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["preflight", "facts", "voice", "build", "captions", "qa", "all"])
    ap.add_argument("--stub", action="store_true", help="build against placeholder Flow/Vids sources (stub outputs only)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    STUB = a.stub
    bp.VOICE_ENV = dict(PLAN["voice"]["env"])
    bp.VOICE_MOOD = PLAN["voice"]["mood_profile"]
    BUILD.mkdir(exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    bp.V3 = BUILD
    bp.WORK = WORK
    bp.SHOTS = SHOTS
    if a.stage in ("preflight", "all"):
        stage_preflight()
    if a.stage in ("facts",):
        stage_facts()
    if a.stage in ("voice", "all"):
        stage_voice(a.only)
    if a.stage in ("build",):
        stage_build(a.dry_run)
    if a.stage in ("all",):
        stage_build(False)
    if a.stage in ("captions", "all"):
        stage_captions()
    if a.stage in ("qa", "all"):
        stage_qa()


if __name__ == "__main__":
    main()
