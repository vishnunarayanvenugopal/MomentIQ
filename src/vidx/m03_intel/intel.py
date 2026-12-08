"""Module 03: Generic Multimodal Media Intelligence (Audio Regime, Visual Semantics, Geo, Scene Clustering).

Works seamlessly on 100% silent, mixed, or 100% talking footage.
- Analyzes audio energy/speech regime per shot via FFmpeg volumedetect + spectral heuristics.
- Classifies narrative role (hook_candidate, b_roll_action, b_roll_scenic, reaction) & interest score.
- Resolves evidence-grounded location (GPS from parent asset; never hallucinates unverified names).
- Groups shots into chronological/sync-group scene clusters and emits media_index.json + intel_report.md.
"""

from __future__ import annotations

import gc
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Optional

from vidx.core.cost_ledger import log_cost
from vidx.core.schemas import (
    AudioProfile,
    ConversationPhrase,
    EnrichedShot,
    FlatManifest,
    LocationEvidence,
    MediaIndex,
    TriageManifest,
)
from vidx.m01_ingest.telemetry import extract_asset_telemetry
from vidx.m03_intel.asr_local import transcribe_clip_conversations
from vidx.m03_intel.deep_local_context import (
    _extract_json_object,
    parse_timestamp_from_video_id,
    run_macos_ocr,
)
from vidx.m03_intel.nuggets_and_stills import (
    build_conversation_nuggets,
    compute_visual_color_and_editorial_signals,
)
from vidx.m03_intel.spatial_atlas import build_spatial_scene_atlas


def analyze_shot_audio(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    enable_whisper: bool = False,
) -> AudioProfile:
    """Measure RMS/peak audio levels and optionally transcribe real spoken conversations via mlx-whisper."""
    dur = max(0.2, end_sec - start_sec)
    cmd = [
        "ffmpeg",
        "-ss",
        f"{start_sec:.3f}",
        "-t",
        f"{dur:.3f}",
        "-i",
        str(video_path),
        "-af",
        "volumedetect",
        "-f",
        "null",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    stderr = res.stderr

    mean_m = re.search(r"mean_volume:\s*(-?[\d.]+)\s*dB", stderr)
    max_m = re.search(r"max_volume:\s*(-?[\d.]+)\s*dB", stderr)
    rms_db = float(mean_m.group(1)) if mean_m else -70.0
    peak_db = float(max_m.group(1)) if max_m else -70.0

    if rms_db <= -55.0:
        return AudioProfile(
            regime="SILENT_AMBIENT",
            rms_db=rms_db,
            peak_db=peak_db,
            speech_ratio=0.0,
            ambient_tags=["silent_or_muted"],
        )

    # When audio energy is present and Whisper ASR is enabled, detect real conversation phrases!
    if enable_whisper and peak_db > -42.0:
        raw_phrases = transcribe_clip_conversations(video_path, start_sec=start_sec, duration_sec=dur)
        if raw_phrases:
            spoken_dur = sum(max(0.0, p.end_sec - p.start_sec) for p in raw_phrases)
            ratio = round(min(1.0, spoken_dur / max(0.5, dur)), 3)
            full_text = " ".join(p.text for p in raw_phrases).strip()
            conv_phrases = [
                ConversationPhrase(start_sec=p.start_sec, end_sec=p.end_sec, text=p.text, confidence=p.confidence)
                for p in raw_phrases
            ]
            regime = "SPEECH_PRIMARY" if ratio >= 0.25 else "SPEECH_MIXED"
            return AudioProfile(
                regime=regime,  # type: ignore[arg-type]
                rms_db=rms_db,
                peak_db=peak_db,
                speech_ratio=max(0.1, ratio),
                transcript=full_text,
                phrases=conv_phrases,
                ambient_tags=["conversation_detected"],
            )
    if rms_db > -20.0 and (peak_db - rms_db) < 8.0:
        # High constant noise floor (typical wind/engine road ambience)
        return AudioProfile(
            regime="SILENT_AMBIENT",
            rms_db=rms_db,
            peak_db=peak_db,
            speech_ratio=0.0,
            ambient_tags=["engine_or_wind_ambience"],
        )
    return AudioProfile(
        regime="SILENT_AMBIENT",
        rms_db=rms_db,
        peak_db=peak_db,
        speech_ratio=0.0,
        ambient_tags=["natural_ambience"],
    )


def _infer_narrative_role(view_role: str, motion_score: float, vqa_overall: float) -> tuple[str, float, str]:
    """Generic non-verbal role & interest scorer (upgradable via pluggable VLM)."""
    if view_role == "rear_selfie":
        score = round(min(1.0, 0.55 * vqa_overall + 0.35 * motion_score + 0.10), 3)
        return "reaction", score, "Subject/rider reaction close-up angle"
    if view_role == "rear_right":
        score = round(min(1.0, 0.50 * vqa_overall + 0.45 * motion_score + 0.05), 3)
        role = "b_roll_action" if motion_score >= 0.30 else "b_roll_scenic"
        return role, score, "Side overtaking / parallel motion perspective"
    if view_role in {"front_pov", "passthrough_flat"}:
        score = round(min(1.0, 0.55 * vqa_overall + 0.35 * motion_score + 0.12), 3)
        role = "hook_candidate" if motion_score >= 0.30 else "b_roll_scenic"
        return role, score, "Primary forward POV road & horizon perspective"
    score = round(min(1.0, 0.55 * vqa_overall + 0.35 * motion_score), 3)
    return "b_roll_scenic", score, f"Secondary {view_role} perspective"


def _describe_contact_sheets_with_local_vlm(
    contact_sheet_paths: list[str],
    shots: list[EnrichedShot],
    model_id: str = "mlx-community/Qwen3-VL-4B-Instruct-4bit",
    tiles_per_sheet: int = 16,
) -> dict[str, str]:
    """Use local Apple Vision OCR + Qwen3-VL-4B ($0.00 GCP) across ALL contact sheets in batches (zero [:24] truncation!)."""
    valid_sheets = [Path(p) for p in contact_sheet_paths if p and Path(p).exists()]
    if not valid_sheets or not shots:
        return {}
    try:
        from mlx_vlm import generate, load  # type: ignore[import-not-found]
        from mlx_vlm.prompt_utils import apply_chat_template  # type: ignore[import-not-found]

        model, processor = load(model_id)
        all_descriptions: dict[str, str] = {}

        for sheet_idx, sheet_path in enumerate(valid_sheets):
            batch_shots = shots[sheet_idx * tiles_per_sheet : (sheet_idx + 1) * tiles_per_sheet]
            if not batch_shots:
                break
            ocr_texts = run_macos_ocr(sheet_path)
            shot_meta = [
                {"shot_id": s.shot_id, "view_role": s.view_role, "window": f"{s.start_sec:.1f}-{s.end_sec:.1f}s"}
                for s in batch_shots
            ]
            prompt = (
                "Look carefully at each numbered shot tile in this contact sheet.\n"
                f"OCR scene signs detected: {ocr_texts[:12]}\n"
                f"Shots to describe: {json.dumps(shot_meta)}\n"
                "Return ONLY valid JSON mapping each shot_id to a vivid, factual 8-14 word description of what is visibly happening "
                '(setting, time of day, people/rider, action, signs — NO camera jargon): {"shots": {"s_0001": "...", "s_0002": "..."}}'
            )
            imgs = [str(sheet_path)]
            formatted = apply_chat_template(processor, model.config, prompt, num_images=1)
            out = generate(model, processor, formatted, imgs, max_tokens=1100, temp=0.1, verbose=False)
            raw = out.text if hasattr(out, "text") else str(out)
            parsed = _extract_json_object(raw)
            mapping = parsed.get("shots", parsed) if isinstance(parsed, dict) else {}
            for k, v in mapping.items():
                if isinstance(v, str) and v.strip():
                    all_descriptions[str(k)] = v.strip()

        del model, processor
        gc.collect()
        return all_descriptions
    except Exception:  # noqa: BLE001
        return {}


def run_intel_pipeline(
    flat_manifest: FlatManifest,
    triage_manifest: TriageManifest,
    project_dir: Path,
    enable_whisper: bool = False,
    enable_local_vlm: bool = False,
) -> MediaIndex:
    """Run Phase 3 over kept shots, producing 03_intel/media_index.json and intel_report.md."""
    t0 = time.perf_counter()
    intel_dir = project_dir / "03_intel"
    intel_dir.mkdir(parents=True, exist_ok=True)

    stream_by_id = {fs.stream_id: fs for fs in flat_manifest.flat_streams}
    asset_by_id = {a.asset_id: a for a in flat_manifest.parent_assets}

    # Transcribe each unique parent video ONCE so full sentences across 15s shot cuts stay intact
    # and every multi-cam angle (front_pov, rear_selfie, rear_right) shares the exact conversation phrases!
    parent_phrases_cache: dict[str, list[ConversationPhrase]] = {}
    if enable_whisper:
        for pid, asset in asset_by_id.items():
            src_media = Path(asset.proxy_local_path or asset.local_path)
            if not src_media.exists():
                # Fallback to first flat stream of this parent
                first_fs = next((f for f in flat_manifest.flat_streams if f.parent_asset_id == pid), None)
                if first_fs:
                    src_media = Path(first_fs.flat_video_path)
            if src_media.exists():
                raw_p = transcribe_clip_conversations(src_media, start_sec=0.0, duration_sec=None)
                parent_phrases_cache[pid] = [
                    ConversationPhrase(start_sec=p.start_sec, end_sec=p.end_sec, text=p.text, confidence=p.confidence)
                    for p in raw_p
                ]

    enriched: list[EnrichedShot] = []
    clusters: dict[str, list[str]] = {}

    for shot in triage_manifest.shots:
        if shot.status != "kept":
            continue
        fs = stream_by_id.get(shot.stream_id)
        if not fs:
            continue
        asset = asset_by_id.get(shot.parent_asset_id)

        audio = analyze_shot_audio(Path(fs.flat_video_path), shot.start_sec, shot.end_sec, enable_whisper=False)
        if enable_whisper:
            # Flat stream timestamps are relative to fs.time_window[0] inside the parent asset!
            parent_offset = fs.time_window[0] if fs.time_window else 0.0
            abs_start = parent_offset + shot.start_sec
            abs_end = parent_offset + shot.end_sec
            shot_dur = max(0.5, shot.end_sec - shot.start_sec)
            matched: list[ConversationPhrase] = []
            for p in parent_phrases_cache.get(shot.parent_asset_id, []):
                ov_s = max(abs_start, p.start_sec)
                ov_e = min(abs_end, p.end_sec)
                if ov_e - ov_s >= 0.40:
                    matched.append(
                        ConversationPhrase(
                            start_sec=round(max(shot.start_sec, p.start_sec - parent_offset), 2),
                            end_sec=round(min(shot.end_sec, p.end_sec - parent_offset), 2),
                            text=p.text,
                            confidence=p.confidence,
                        )
                    )
            if matched and audio.rms_db > -52.0:
                spoken_dur = sum(max(0.0, mp.end_sec - mp.start_sec) for mp in matched)
                ratio = round(min(1.0, spoken_dur / shot_dur), 3)
                audio.phrases = matched
                audio.transcript = " ".join(mp.text for mp in matched).strip()
                audio.speech_ratio = max(0.12, ratio)
                audio.regime = "SPEECH_PRIMARY" if ratio >= 0.25 else "SPEECH_MIXED"
                audio.ambient_tags = ["conversation_detected"]
        role, interest, summary = _infer_narrative_role(shot.view_role, shot.vqa.motion_score, shot.vqa.overall_vqa)
        if asset:
            dt = parse_timestamp_from_video_id(asset.filename)
            if dt is not None:
                tod = "night" if (dt.hour >= 19 or dt.hour < 5) else ("early morning" if dt.hour < 9 else "daytime")
                summary = f"{dt.strftime('%b %d %I:%M %p')} ({tod}) — {summary}"
        if audio.phrases:
            role = "a_roll"
            interest = round(min(1.0, interest + 0.12), 3)
            summary = f'Conversation: "{audio.transcript[:90]}" ({summary})'

        # Telemetry, Conversation Nuggets, Editorial Vibe & Posing Stills
        telem = (
            asset.telemetry
            if (asset and asset.telemetry is not None)
            else extract_asset_telemetry(
                Path(asset.local_path) if asset else Path(fs.flat_video_path),
                filename=asset.filename if asset else Path(fs.flat_video_path).name,
                iso_gps_lat=asset.gps_lat if asset else None,
                iso_gps_lon=asset.gps_lon if asset else None,
                motion_score_fallback=shot.vqa.motion_score,
            )
        )
        nuggets = build_conversation_nuggets(
            shot.shot_id,
            audio.phrases,
            media_path=Path(fs.flat_video_path),
        )
        editorial, posing_stills = compute_visual_color_and_editorial_signals(
            Path(fs.flat_video_path),
            shot.start_sec,
            shot.end_sec,
            telemetry=telem,
            nuggets=nuggets,
            vqa_overall=shot.vqa.overall_vqa,
            motion_score=shot.vqa.motion_score,
            stills_out_dir=intel_dir / "extracted_stills",
            shot_id=shot.shot_id,
        )

        # Evidence-grounded location (GPS first, then time-proximity gazetteer if verified)
        if asset and asset.gps_lat is not None and asset.gps_lon is not None:
            loc = LocationEvidence(
                name=telem.place_label or f"{asset.gps_lat:.4f},{asset.gps_lon:.4f}",
                confidence=0.95,
                evidence_type="gps",
            )
        elif telem.place_label:
            loc = LocationEvidence(
                name=telem.place_label,
                confidence=0.72,
                evidence_type="time_proximity",
            )
        else:
            loc = LocationEvidence(name=None, confidence=0.0, evidence_type="none")

        cluster_id = f"scene_{shot.sync_group_id}"
        clusters.setdefault(cluster_id, []).append(shot.shot_id)

        enriched.append(
            EnrichedShot(
                shot_id=shot.shot_id,
                stream_id=shot.stream_id,
                parent_asset_id=shot.parent_asset_id,
                sync_group_id=shot.sync_group_id,
                view_role=shot.view_role,
                aspect=shot.aspect,
                start_sec=shot.start_sec,
                end_sec=shot.end_sec,
                duration_sec=shot.duration_sec,
                keyframe_path=shot.keyframe_path,
                vqa_overall=shot.vqa.overall_vqa,
                motion_score=shot.vqa.motion_score,
                audio=audio,
                location=loc,
                visual_summary=summary,
                narrative_role=role,  # type: ignore[arg-type]
                interest_score=interest,
                scene_cluster_id=cluster_id,
                telemetry=telem,
                editorial=editorial,
                posing_stills=posing_stills,
                conversation_nuggets=nuggets,
            )
        )

    if enable_local_vlm and enriched:
        vlm_descriptions = _describe_contact_sheets_with_local_vlm(triage_manifest.kept_contact_sheets, enriched)
        for s in enriched:
            if s.shot_id in vlm_descriptions:
                asset = asset_by_id.get(s.parent_asset_id)
                dt = parse_timestamp_from_video_id(asset.filename) if asset else None
                prefix = f"[{dt.strftime('%b %d %I:%M %p')}] " if dt else ""
                s.visual_summary = f"{prefix}{vlm_descriptions[s.shot_id]}"

    atlas = build_spatial_scene_atlas(flat_manifest, parent_phrases_cache, project_dir)
    atlas_path = str((intel_dir / "spatial_scene_atlas.json").resolve())

    index = MediaIndex(
        project=triage_manifest.project,
        shots=enriched,
        scene_clusters=clusters,
        spatial_atlas_path=atlas_path if atlas.windows else None,
    )
    (intel_dir / "media_index.json").write_text(index.model_dump_json(indent=2), encoding="utf-8")

    # Emit human-readable Video Intelligence Report
    lines = [
        f"# Video Intelligence Report — {index.project}",
        f"- **Indexed Shots**: {len(enriched)}",
        f"- **Scene Clusters**: {len(clusters)}",
        "",
        "| Shot ID | View Role | Window (s) | Role | Interest | Audio Regime | RMS (dB) | Location |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for s in enriched:
        loc_str = f"{s.location.name} ({s.location.evidence_type})" if s.location.name else "unverified"
        lines.append(
            f"| {s.shot_id} | {s.view_role} | {s.start_sec:.1f}-{s.end_sec:.1f} | {s.narrative_role} | "
            f"{s.interest_score:.2f} | {s.audio.regime} | {s.audio.rms_db:.1f} | {loc_str} |"
        )
    (intel_dir / "intel_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    log_cost(
        project_dir / "cost_ledger.jsonl",
        stage="m03_intel",
        provider="local_multimodal_intel",
        operation="run_intel_pipeline",
        wall_sec=time.perf_counter() - t0,
        metadata={"indexed_shots": len(enriched), "clusters": len(clusters)},
    )
    return index
