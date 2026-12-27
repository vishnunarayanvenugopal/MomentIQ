"""Shared insert table + incremental manifest writer for Track B.

Writes only under projects/momentiq_tech_explainer/inserts/.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]  # <repo>/projects/momentiq_tech_explainer/inserts/scripts/manifest_util.py
X = REPO / "projects/momentiq_tech_explainer"
INS = X / "inserts"
OUT = INS / "out"
WORK = INS / "work"
FILM = REPO / "projects/full_bike_trip_film"

# id: (kind, tier, render_sec, tag)
TABLE = {
    "R01_ride_montage": ("real", "P1", 6.3, "REAL FOOTAGE · six shots from the ride · Insta360 X5"),
    "R01b_raw_fisheye_pip": ("real", "P2", 6.3, "REAL FOOTAGE · raw dual-fisheye as the camera shot it"),
    "D00_pipeline_overview": ("diagram", "P0", 4.0, "ARCHITECTURE · MomentIQ · six local phases"),
    "R02_raw_dual_fisheye": ("real", "P0", 6.1, "REAL FOOTAGE · raw .lrv · two lens circles · clip 019"),
    "S02_drive_audit_and_disk": ("screen", "P2", 4.5, "REAL PIPELINE OUTPUT · Drive audit · verbatim rows"),
    "D00b_local_only_rail": ("diagram", "P2", 4.4, "ARCHITECTURE · 100% local · $0.00 cloud spend"),
    "R03a_lens_order_ab": ("real", "P1", 6.3, "REPRODUCED ON REAL CLIP 019 · lens order bug vs fix"),
    "D01_phase1_lens_gyro": ("diagram", "P0", 4.0, "ARCHITECTURE · Phase 1 · lens order + gyro leveling"),
    "R03b_raw_vs_leveled_4angle": ("real", "P0", 6.0, "REAL · 4-direction reframe (clip 019) · real IMU tilt trace (clip 019)"),
    "R04_four_direction_scan": ("real", "P0", 7.0, "REAL · 4-direction crawl frames · clip 20251225_184 · real scores"),
    "D02_phase2_rolling_crawl": ("diagram", "P0", 7.4, "ARCHITECTURE · Phase 2 · disk-safe rolling crawl"),
    "D03_phase3_asr_vlm": ("diagram", "P0", 4.0, "ARCHITECTURE · Phase 3 · ASR + vision-language"),
    "R05a_whisper_dialogue": ("real", "P1", 4.7, "REAL DIALOGUE · transcript from the film plan · local Whisper"),
    "R05b_vlm_grounding": ("real", "P0", 5.6, "REAL · Qwen3-VL captions + grounding verdicts · film plan v0.9.0"),
    "S05_sqlite_query": ("screen", "P2", 4.0, "REAL QUERY · shot_window_index.sqlite · read-only"),
    "S06_story_yaml": ("screen", "P1", 6.2, "REAL STORY YAML · Chechi beat · v0.9.0 config"),
    "D04_phase4_compiler": ("diagram", "P0", 4.0, "ARCHITECTURE · Phase 4 · story compiler"),
    "R06_yaml_to_shot_chechi": ("real", "P0", 7.0, "REAL FOOTAGE · Chechi's shop, Wayanad · graded by the pipeline"),
    "D05_phase5_voice_master": ("diagram", "P0", 4.7, "ARCHITECTURE · Phase 5 · voice + master"),
    "R07_ducking_and_lufs": ("real", "P1", 7.3, "REAL AUDIO · this explainer's own voice and music envelopes"),
    "D06_phase6_gates": ("diagram", "P0", 8.1, "ARCHITECTURE · Phase 6 · three fail-closed gates"),
    "S08_gate_summary_and_packet": ("screen", "P1", 12.4, "REAL GATE ARTIFACTS · v0.9.0 film · verbatim summary"),
    "R09_film_sizzle": ("real", "P0", 6.4, "REAL FOOTAGE · six beats of the finished film · graded"),
    "R09b_grade_before_after": ("real", "P0", 5.2, "REAL FOOTAGE · Chechi's shop · source vs pipeline grade"),
    "S10_cost_ledger": ("screen", "P1", 4.0, "REAL LEDGER · cost_ledger.jsonl · verbatim rows"),
    "D07_open_stack": ("diagram", "P2", 4.0, "ARCHITECTURE · open models on Apple Silicon"),
    "R10_memories_montage": ("real", "P1", 7.5, "REAL FOOTAGE · Chechi's farewell · Poondi campfire"),
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe(p: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name,width,height,r_frame_rate,pix_fmt,nb_frames:format=duration",
         "-of", "json", str(p)], capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def relpath(p) -> str:
    p = Path(p)
    try:
        return str(p.resolve().relative_to(REPO))
    except Exception:
        return str(p)


def register(insert_id: str, provenance: list | None = None, status: str = "final", extra: dict | None = None) -> dict:
    """Upsert one insert into out/manifest.json (re-reads the file each time)."""
    kind, tier, render, tag = TABLE[insert_id]
    f = OUT / f"{insert_id}.mp4"
    pr = probe(f)
    dur = float(pr["format"]["duration"])
    entry = {
        "id": insert_id, "file": f.name, "kind": kind, "tier": tier,
        "duration_sec": round(dur, 3), "sha256": sha256_file(f), "tag": tag,
        "provenance": provenance or [], "status": status,
    }
    if extra:
        entry.update(extra)
    mp = OUT / "manifest.json"
    man = json.loads(mp.read_text()) if mp.exists() else {"version": "inserts-1.0", "inserts": []}
    man["inserts"] = [e for e in man["inserts"] if e["id"] != insert_id] + [entry]
    order = list(TABLE)
    man["inserts"].sort(key=lambda e: order.index(e["id"]) if e["id"] in order else 999)
    mp.write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n")
    return entry


def prov(path, in_sec=None, out_sec=None, **kw) -> dict:
    d = {"path": relpath(path)}
    if in_sec is not None:
        d["in_sec"] = round(float(in_sec), 3)
    if out_sec is not None:
        d["out_sec"] = round(float(out_sec), 3)
    d.update(kw)
    return d
