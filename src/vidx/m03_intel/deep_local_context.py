"""100% Local Apple Silicon Deep Context Extractor + Cross-Video Episode Grouper ($0.00 GCP Cost).

Combines:
1. macOS Apple Vision Neural Engine OCR (`ocrmac`) on contact sheets to catch real venue/store signs
   ("MALL OF ASIA", "RIMOWA", highway boards) before VLM downsizing.
2. Local `mlx-vlm` (Qwen3-VL 4-bit on Metal) conditioned on the contact sheet + OCR + audio facts +
   any Teacher few-shot corrections from `datasets/teacher_few_shots.jsonl`.
3. Cross-video chronological Episode Clustering (separating distinct outings/days automatically).
"""

from __future__ import annotations

import gc
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, Field

from vidx.core.cost_ledger import log_cost

DEFAULT_INTEL_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "intel_local.yaml"
TEACHER_FEW_SHOTS_PATH = Path(__file__).resolve().parents[3] / "datasets" / "teacher_few_shots.jsonl"


class ShotTimelineDetail(BaseModel):
    shot_id: str
    view_role: str
    start_sec: float
    end_sec: float
    recommended_in_sec: float
    recommended_out_sec: float
    usable: bool = True
    editorial_role: str = "b_roll"
    story_score: float = Field(0.7, ge=0.0, le=1.0)
    whats_happening: str = ""
    defect_reason: str = ""


class DeepVideoContext(BaseModel):
    video_id: str
    recorded_timestamp: Optional[str] = None
    episode_id: str = "ep_01"
    episode_label: str = ""
    ocr_detected_texts: list[str] = Field(default_factory=list)
    venue_or_location_guess: Optional[str] = None
    location_evidence: str = "none"
    environment_setting: str = "unknown"
    lighting_and_mood: str = "unknown"
    camera_mount_style: str = "unknown"
    people_and_cast: str = "unknown"
    whats_happening_narrative: str = ""
    best_hero_shots: list[str] = Field(default_factory=list)
    defect_or_occluded_shots: list[str] = Field(default_factory=list)
    shot_timelines: list[ShotTimelineDetail] = Field(default_factory=list)
    story_hook_idea: str = ""
    editorial_tags: list[str] = Field(default_factory=list)
    local_confidence: float = Field(0.75, ge=0.0, le=1.0)
    judge_score_0_5: Optional[float] = None
    judge_notes: str = ""


def parse_timestamp_from_video_id(video_id: str) -> Optional[datetime]:
    """Parse YYYYMMDD_HHMMSS embedded in filenames like vid_20251216_214902_00_004."""
    m = re.search(r"(20\d{2})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})", video_id)
    if not m:
        return None
    y, mo, d, hh, mm, ss = (int(g) for g in m.groups())
    try:
        return datetime(y, mo, d, hh, mm, ss)
    except ValueError:
        return None


def assign_episodes(video_ids: list[str], gap_hours: float = 3.0) -> dict[str, tuple[str, str]]:
    """Group sorted video_ids into distinct chronological Episodes whenever time gap >= gap_hours."""
    dated: list[tuple[str, Optional[datetime]]] = [(vid, parse_timestamp_from_video_id(vid)) for vid in sorted(video_ids)]
    ep_idx = 1
    prev_dt: Optional[datetime] = None
    mapping: dict[str, tuple[str, str]] = {}
    ep_start_dt: Optional[datetime] = None

    for vid, dt in dated:
        if dt is not None and prev_dt is not None:
            delta_h = (dt - prev_dt).total_seconds() / 3600.0
            if delta_h >= gap_hours:
                ep_idx += 1
                ep_start_dt = dt
        if ep_start_dt is None and dt is not None:
            ep_start_dt = dt

        ep_id = f"ep_{ep_idx:02d}"
        if ep_start_dt is not None:
            tod = "Night" if (ep_start_dt.hour >= 19 or ep_start_dt.hour < 5) else (
                "Morning" if ep_start_dt.hour < 12 else "Afternoon/Evening"
            )
            label = f"Episode {ep_idx}: {ep_start_dt.strftime('%Y-%m-%d')} {tod}"
        else:
            label = f"Episode {ep_idx}"
        mapping[vid] = (ep_id, label)
        if dt is not None:
            prev_dt = dt

    return mapping


def run_macos_ocr(image_path: Path, min_conf: float = 0.45) -> list[str]:
    """Extract real scene text via Apple Vision Neural Engine (`ocrmac`), ignoring our burned-in tile headers."""
    if not image_path.exists():
        return []
    try:
        from ocrmac import ocrmac  # type: ignore[import-not-found]

        annotations = ocrmac.OCR(str(image_path), recognition_level="accurate").recognize()
    except Exception:  # noqa: BLE001
        return []

    header_noise = re.compile(r"(s_\d{3,4}|front_|rear_|passthrou|q=\d\.\d|\d+\.\d-\d+\.\ds|KEEP|DROP|t=\d+)", re.I)
    cleaned: list[str] = []
    seen: set[str] = set()
    for text, conf, _bbox in annotations:
        t_clean = text.strip()
        if conf < min_conf or len(t_clean) < 3:
            continue
        if header_noise.search(t_clean):
            continue
        key = t_clean.upper()
        if key not in seen:
            seen.add(key)
            cleaned.append(t_clean)
    return cleaned[:15]


def _load_teacher_hints(limit: int = 3) -> str:
    if not TEACHER_FEW_SHOTS_PATH.exists():
        return ""
    rules: list[str] = []
    for line in TEACHER_FEW_SHOTS_PATH.read_text(encoding="utf-8").splitlines()[-limit:]:
        if line.strip():
            obj = json.loads(line)
            if obj.get("teacher_rule"):
                rules.append(f"- {obj['teacher_rule']}")
    if not rules:
        return ""
    return "Teacher Calibration Rules from Prior Audits:\n" + "\n".join(rules) + "\n\n"


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Robustly pull the first JSON object out of VLM output."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, re.DOTALL)
    candidate = fenced.group(1) if fenced else raw_text
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(candidate[start : end + 1])
    raise ValueError(f"No valid JSON object found in VLM output: {raw_text[:200]}")


def enrich_catalog_with_local_vlm(
    catalog_root: Path,
    config_path: Optional[Path] = None,
) -> list[DeepVideoContext]:
    """Run 100% local OCR + MLX-VLM over all videos in catalog_root ($0.00 GCP cost)."""
    t0 = time.perf_counter()
    cfg = yaml.safe_load((config_path or DEFAULT_INTEL_CONFIG).read_text(encoding="utf-8"))
    model_id = cfg["local_vlm"]["model_id"]
    max_tokens = max(int(cfg["local_vlm"].get("max_tokens", 3200)), 3200)
    min_ocr_conf = float(cfg["ocr"].get("min_confidence", 0.45))
    gap_hours = float(cfg["episodes"].get("gap_hours_new_episode", 3.0))

    vid_dirs = sorted(d for d in catalog_root.iterdir() if d.is_dir() and (d / "metadata.json").exists())
    ep_map = assign_episodes([d.name for d in vid_dirs], gap_hours=gap_hours)

    # Step 1: Run lightweight macOS Vision OCR across all contact sheets FIRST before loading VLM
    ocr_by_vid: dict[str, list[str]] = {}
    for d in vid_dirs:
        sheet = d / "contact_sheet.jpg"
        ocr_by_vid[d.name] = run_macos_ocr(sheet, min_conf=min_ocr_conf) if cfg["ocr"].get("enabled", True) else []

    # Step 2: Load 4-bit MLX-VLM once, process each contact sheet, then unload cleanly
    from mlx_vlm import generate, load  # type: ignore[import-not-found]
    from mlx_vlm.prompt_utils import apply_chat_template  # type: ignore[import-not-found]

    model, processor = load(model_id)
    teacher_hints = _load_teacher_hints()
    results: list[DeepVideoContext] = []

    try:
        for d in vid_dirs:
            vid_id = d.name
            existing_dc_p = d / "deep_context.json"
            if existing_dc_p.exists():
                prev_dc = DeepVideoContext.model_validate_json(existing_dc_p.read_text(encoding="utf-8"))
                if prev_dc.local_confidence > 0.5 and prev_dc.shot_timelines and not prev_dc.shot_timelines[0].whats_happening.lstrip().startswith("{"):
                    results.append(prev_dc)
                    continue
            meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
            tl = json.loads((d / "timeline_analysis.json").read_text(encoding="utf-8"))
            sheet = d / "contact_sheet.jpg"
            ep_id, ep_label = ep_map[vid_id]
            dt = parse_timestamp_from_video_id(vid_id)
            rec_str = dt.isoformat() if dt else None
            ocr_texts = ocr_by_vid.get(vid_id, [])
            events = tl.get("events", [])
            shot_specs = [
                f"{e['shot_id']} ({e['view_role']}, {e['start_sec']:.1f}s-{e['end_sec']:.1f}s)"
                for e in events
            ]

            prompt = (
                f"{teacher_hints}"
                "You are a senior video editor analyzing a multi-shot storyboard contact sheet from a 360/action camera.\n"
                f"Video ID: {vid_id} | Recorded Local Time: {rec_str or 'unknown'} | Duration: {meta.get('duration_sec', 0):.1f}s\n"
                f"Exact Shots & Timestamps on this sheet: {shot_specs}\n"
                f"Apple Vision OCR texts detected on signage/clothes: {ocr_texts if ocr_texts else 'none'}\n\n"
                "Carefully inspect EVERY tile in the contact sheet (matching s_0001..s_XXXX labels above each tile).\n"
                "For EACH shot in the sheet, provide its exact timestamped analysis in `shot_timelines` so an AI Story Planner knows:\n"
                "- Exact what is visible/happening in THAT specific time window & camera angle.\n"
                "- `usable`: false if occluded by fingers/hand, chin-only cropped face, severe blur, or boring clutter.\n"
                "- `recommended_in_sec` and `recommended_out_sec`: tightest, best sub-cut inside [start_sec, end_sec] for editing.\n"
                "- `editorial_role`: hero_hook | establishing | action_b_roll | reaction_cutaway | transition | reject_defect.\n"
                "- Only name a specific venue if grounded by OCR/script (never assume Manila without evidence).\n\n"
                "Return ONLY valid JSON with these exact keys:\n"
                "{\n"
                '  "venue_or_location_guess": "string or null",\n'
                '  "location_evidence": "ocr | visual_generic | none",\n'
                '  "environment_setting": "short snake_case tag",\n'
                '  "lighting_and_mood": "short description",\n'
                '  "camera_mount_style": "e.g. handheld_selfie_walk | handlebar_or_mirror_motorcycle_mount",\n'
                '  "people_and_cast": "who is visible and what they are doing",\n'
                '  "whats_happening_narrative": "2-3 rich sentences summarizing the whole clip",\n'
                '  "story_hook_idea": "1 punchy hook idea",\n'
                '  "editorial_tags": ["tag1", "tag2"],\n'
                '  "local_confidence": 0.88,\n'
                '  "shot_timelines": [\n'
                '    {\n'
                '      "shot_id": "s_0001",\n'
                '      "recommended_in_sec": 0.5,\n'
                '      "recommended_out_sec": 8.0,\n'
                '      "usable": true,\n'
                '      "editorial_role": "hero_hook",\n'
                '      "story_score": 0.94,\n'
                '      "whats_happening": "Concise 1-sentence (max 18 words) visual & motion description in this exact window",\n'
                '      "defect_reason": ""\n'
                "    }\n"
                "  ]\n"
                "}"
            )

            formatted = apply_chat_template(processor, model.config, prompt, num_images=1)
            gen_out = generate(
                model,
                processor,
                formatted,
                [str(sheet)],
                max_tokens=max_tokens,
                temp=float(cfg["local_vlm"].get("temperature", 0.1)),
                verbose=False,
            )
            raw_text = gen_out.text if hasattr(gen_out, "text") else str(gen_out)

            try:
                parsed = _extract_json_object(raw_text)
            except Exception:  # noqa: BLE001
                parsed = {
                    "whats_happening_narrative": raw_text.strip()[:400],
                    "local_confidence": 0.4,
                }

            # Align VLM shot_timelines strictly to ground-truth timestamps from timeline_analysis.json
            raw_shots_by_id = {
                str(item.get("shot_id", "")): item
                for item in (parsed.get("shot_timelines") or [])
                if isinstance(item, dict)
            }
            aligned_shots: list[ShotTimelineDetail] = []
            hero_list: list[str] = []
            defect_list: list[str] = []

            for ev in events:
                sid = ev["shot_id"]
                s_start = float(ev["start_sec"])
                s_end = float(ev["end_sec"])
                vrole = ev["view_role"]
                vlm_s = raw_shots_by_id.get(sid, {})

                rec_in = float(vlm_s.get("recommended_in_sec", s_start) or s_start)
                rec_out = float(vlm_s.get("recommended_out_sec", s_end) or s_end)
                # Clamp strictly inside [s_start, s_end] so Story Planner never gets out-of-bounds cuts!
                rec_in = round(max(s_start, min(rec_in, s_end - 0.2)), 2)
                rec_out = round(min(s_end, max(rec_out, rec_in + 0.5)), 2)

                usable = bool(vlm_s.get("usable", True))
                ed_role = str(vlm_s.get("editorial_role") or ("b_roll" if usable else "reject_defect"))
                defect_r = str(vlm_s.get("defect_reason") or "")
                if not usable or ed_role == "reject_defect":
                    usable = False
                    defect_list.append(f"{sid} ({s_start:.1f}-{s_end:.1f}s {vrole}: {defect_r or 'defect'})")
                elif ed_role in {"hero_hook", "establishing"} or float(vlm_s.get("story_score", 0.7) or 0.7) >= 0.88:
                    hero_list.append(f"{sid} ({rec_in:.1f}-{rec_out:.1f}s {vrole})")

                what_str = str(vlm_s.get("whats_happening") or parsed.get("whats_happening_narrative") or ev.get("whats_happening", ""))
                s_score = round(float(np.clip(float(vlm_s.get("story_score", ev.get("interest_score", 0.7)) or 0.7), 0.0, 1.0)), 3) if "np" in globals() else round(max(0.0, min(1.0, float(vlm_s.get("story_score", ev.get("interest_score", 0.7)) or 0.7))), 3)

                detail = ShotTimelineDetail(
                    shot_id=sid,
                    view_role=vrole,
                    start_sec=s_start,
                    end_sec=s_end,
                    recommended_in_sec=rec_in,
                    recommended_out_sec=rec_out,
                    usable=usable,
                    editorial_role=ed_role,
                    story_score=s_score,
                    whats_happening=what_str,
                    defect_reason=defect_r,
                )
                aligned_shots.append(detail)

                # Enrich timeline_analysis.json in-place with exact cut details
                ev["whats_happening"] = what_str
                ev["narrative_role"] = ed_role
                ev["interest_score"] = s_score
                ev["usable"] = usable
                ev["recommended_in_sec"] = rec_in
                ev["recommended_out_sec"] = rec_out
                ev["defect_reason"] = defect_r

            (d / "timeline_analysis.json").write_text(json.dumps(tl, indent=2), encoding="utf-8")

            ctx = DeepVideoContext(
                video_id=vid_id,
                recorded_timestamp=rec_str,
                episode_id=ep_id,
                episode_label=ep_label,
                ocr_detected_texts=ocr_texts,
                venue_or_location_guess=parsed.get("venue_or_location_guess"),
                location_evidence=str(parsed.get("location_evidence", "none")),
                environment_setting=str(parsed.get("environment_setting", "unknown")),
                lighting_and_mood=str(parsed.get("lighting_and_mood", "unknown")),
                camera_mount_style=str(parsed.get("camera_mount_style", "unknown")),
                people_and_cast=str(parsed.get("people_and_cast", "unknown")),
                whats_happening_narrative=str(parsed.get("whats_happening_narrative", "")),
                best_hero_shots=hero_list or [str(x) for x in (parsed.get("best_hero_shots") or [])],
                defect_or_occluded_shots=defect_list or [str(x) for x in (parsed.get("defect_or_occluded_shots") or [])],
                shot_timelines=aligned_shots,
                story_hook_idea=str(parsed.get("story_hook_idea", "")),
                editorial_tags=[str(x) for x in (parsed.get("editorial_tags") or [])],
                local_confidence=float(parsed.get("local_confidence", 0.75) or 0.75),
            )
            (d / "deep_context.json").write_text(ctx.model_dump_json(indent=2), encoding="utf-8")
            results.append(ctx)
    finally:
        # Strict Unified Memory hygiene on 24 GB Mac
        del model
        del processor
        gc.collect()
        try:
            import mlx.core as mx  # type: ignore[import-not-found]

            mx.clear_cache()
        except Exception:  # noqa: BLE001
            pass

    # Update master_index.json with deep_context & episodes
    master_path = catalog_root / "master_index.json"
    if master_path.exists():
        master = json.loads(master_path.read_text(encoding="utf-8"))
        ctx_by_id = {c.video_id: c.model_dump() for c in results}
        for v in master.get("videos", []):
            vid_id = v["metadata"]["video_id"]
            if vid_id in ctx_by_id:
                v["deep_context"] = ctx_by_id[vid_id]
                tl_p = catalog_root / vid_id / "timeline_analysis.json"
                if tl_p.exists():
                    v["timeline"] = json.loads(tl_p.read_text(encoding="utf-8"))
        master["episodes_summary"] = sorted({c.episode_label for c in results})
        master_path.write_text(json.dumps(master, indent=2), encoding="utf-8")

    log_cost(
        catalog_root.parent / "cost_ledger.jsonl",
        stage="m03_deep_local_vlm",
        provider=f"local_mlx_{model_id}",
        operation="enrich_catalog_with_local_vlm",
        wall_sec=time.perf_counter() - t0,
        estimated_usd=0.0,
        metadata={"videos_enriched": len(results), "gcp_usd": 0.0},
    )
    return results
