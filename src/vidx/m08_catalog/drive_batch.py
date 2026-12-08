"""Parallel Google Drive Batch Indexer:
Download (1-10 parallel) -> Analyze (360 reframe + transcript/audio + timeline events) ->
Backup processed info to Drive (VidX_Analysis/<video_id>/) ->
Delete heavy raw video locally (KEEP lightweight processed info locally!).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from vidx.core.cost_ledger import log_cost
from vidx.core.schemas import AspectPreset
from vidx.m01_ingest.ingest import ingest_directory
from vidx.m01_reframe.reframe import run_reframe_pipeline
from vidx.m02_triage.triage import run_triage_pipeline
from vidx.m03_intel.intel import run_intel_pipeline


def _run_gdrive(args: list[str], retries: int = 3) -> str:
    last_err = ""
    for attempt in range(retries):
        res = subprocess.run(["gdrive", *args], capture_output=True, text=True)
        if res.returncode == 0:
            return res.stdout
        last_err = res.stderr.strip() or res.stdout.strip()
        if "rateLimitExceeded" in last_err or "RATE_LIMIT_EXCEEDED" in last_err:
            time.sleep(10 * (attempt + 1))
            continue
        break
    raise RuntimeError(f"gdrive {' '.join(args)} failed: {last_err}")


def list_drive_originals(originals_folder_id: str, limit: int = 100) -> list[dict]:
    """List VID_...-Original subfolders inside Drive Originals folder."""
    raw = _run_gdrive(["readonly", "ls", originals_folder_id, "--max", str(limit), "--json"])
    data = json.loads(raw)
    items = data if isinstance(data, list) else data.get("files", [])
    folders = [
        {"id": it["id"], "name": it["name"]}
        for it in items
        if "folder" in str(it.get("mimeType", "")).lower() and "original" in str(it.get("name", "")).lower()
    ]
    return sorted(folders, key=lambda x: x["name"])


def list_drive_flowstate_exports(parent_root_id: Optional[str]) -> dict[str, dict]:
    """Map 3-digit clip number (e.g. '022', '055') -> pre-exported Insta360 FlowState MP4 in Drive root."""
    if not parent_root_id:
        return {}
    try:
        raw = _run_gdrive(["readonly", "ls", parent_root_id, "--max", "250", "--json"])
        data = json.loads(raw)
        items = data if isinstance(data, list) else data.get("files", [])
    except Exception:  # noqa: BLE001
        return {}
    mapping: dict[str, dict] = {}
    for it in items:
        name = str(it.get("name", ""))
        if name.lower().endswith(".mp4") and name.startswith("VID_20"):
            parts = name.split("_")
            if len(parts) >= 5:
                clip_num = parts[4]
                # Keep smallest clean FlowState MP4 export if multiple trims exist for same clip_num
                cur_sz = int(it.get("size", 0) or 0)
                if clip_num not in mapping or (0 < cur_sz < int(mapping[clip_num].get("size", 10**15) or 10**15)):
                    mapping[clip_num] = it
    return mapping


def find_lrv_or_video_in_folder(folder_id: str, folder_name: str = "", flowstate_map: Optional[dict[str, dict]] = None) -> Optional[dict]:
    """Prefer pre-exported Insta360 FlowState MP4 first (never going back to raw unstabilized .insv when available!)."""
    if folder_name and flowstate_map:
        clip_num = folder_name.replace("-Original", "").split("_")[-1]
        if clip_num in flowstate_map:
            return flowstate_map[clip_num]
    raw = _run_gdrive(["readonly", "ls", folder_id, "--max", "20", "--json"])
    data = json.loads(raw)
    items = data if isinstance(data, list) else data.get("files", [])
    mp4 = next((it for it in items if str(it.get("name", "")).lower().endswith(".mp4")), None)
    if mp4:
        return mp4
    lrv = next((it for it in items if str(it.get("name", "")).lower().endswith(".lrv")), None)
    if lrv:
        return lrv
    return next((it for it in items if str(it.get("name", "")).lower().endswith(".insv")), None)


def _process_single_drive_video(
    folder_info: dict,
    catalog_root: Path,
    tmp_root: Path,
    drive_backup_root_id: Optional[str] = None,
) -> dict:
    """Download 1 video, analyze into per-video folder, optionally back up to Drive, delete raw video."""
    t0 = time.perf_counter()
    folder_name = folder_info["name"]
    video_id = folder_name.replace("-Original", "").lower()
    vid_catalog_dir = catalog_root / video_id
    meta_path = vid_catalog_dir / "metadata.json"

    # Skip already-processed videos (resumable across 100+ files!)
    if meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    file_item = find_lrv_or_video_in_folder(folder_info["id"])
    if not file_item:
        return {"video_id": video_id, "status": "skipped_empty", "folder_id": folder_info["id"]}

    work_dir = tmp_root / video_id
    raw_dir = work_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    local_file = raw_dir / file_item["name"]

    try:
        # 1. Download lightweight .lrv / video
        _run_gdrive(["readonly", "download", file_item["id"], "--out", str(local_file)])

        # 2. Run Phase 1 (Ingest + 360 Multi-View Reframe) -> Phase 2 (Triage) -> Phase 3 (Intel)
        ingest_m = ingest_directory(raw_dir, work_dir, video_id)
        flat_m = run_reframe_pipeline(ingest_m, work_dir, aspects=[AspectPreset.LANDSCAPE_16_9])
        triage_m = run_triage_pipeline(flat_m, work_dir, aspect_filter=AspectPreset.LANDSCAPE_16_9)
        intel_m = run_intel_pipeline(flat_m, triage_m, work_dir)

        # 3. Assemble clean permanent local catalog folder (<video_id>/)
        vid_catalog_dir.mkdir(parents=True, exist_ok=True)
        asset = ingest_m.assets[0] if ingest_m.assets else None

        metadata = {
            "video_id": video_id,
            "asset_id": asset.asset_id if asset else video_id,
            "drive_folder_id": folder_info["id"],
            "drive_folder_name": folder_name,
            "drive_source_file_id": file_item["id"],
            "drive_source_filename": file_item["name"],
            "projection_type": asset.projection_type.value if asset else "unknown",
            "duration_sec": asset.duration_sec if asset else 0.0,
            "gps_lat": asset.gps_lat if asset else None,
            "gps_lon": asset.gps_lon if asset else None,
            "processed_at": datetime.now(timezone.utc).isoformat(),
            "status": "processed",
        }
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        transcript_doc = {
            "video_id": video_id,
            "has_speech": any(s.audio.speech_ratio > 0.05 for s in intel_m.shots),
            "segments": [
                {
                    "shot_id": s.shot_id,
                    "start_sec": s.start_sec,
                    "end_sec": s.end_sec,
                    "audio_regime": s.audio.regime,
                    "rms_db": s.audio.rms_db,
                    "ambient_tags": s.audio.ambient_tags,
                    "transcript": s.audio.transcript,
                }
                for s in intel_m.shots
            ],
        }
        (vid_catalog_dir / "transcript.json").write_text(json.dumps(transcript_doc, indent=2), encoding="utf-8")

        timeline_doc = {
            "video_id": video_id,
            "total_events": len(intel_m.shots),
            "events": [
                {
                    "shot_id": s.shot_id,
                    "view_role": s.view_role,
                    "start_sec": s.start_sec,
                    "end_sec": s.end_sec,
                    "whats_happening": s.visual_summary,
                    "narrative_role": s.narrative_role,
                    "interest_score": s.interest_score,
                    "vqa_overall": s.vqa_overall,
                    "motion_score": s.motion_score,
                    "location": s.location.model_dump(),
                }
                for s in intel_m.shots
            ],
        }
        (vid_catalog_dir / "timeline_analysis.json").write_text(json.dumps(timeline_doc, indent=2), encoding="utf-8")

        # Copy compact visual sheets & summary.md into permanent catalog
        intel_md = work_dir / "03_intel" / "intel_report.md"
        if intel_md.exists():
            shutil.copy2(intel_md, vid_catalog_dir / "summary.md")
        if triage_m.kept_contact_sheets:
            shutil.copy2(triage_m.kept_contact_sheets[0], vid_catalog_dir / "contact_sheet.jpg")
        for _, sheet_p in flat_m.compass_audit_sheets.items():
            if Path(sheet_p).exists():
                shutil.copy2(sheet_p, vid_catalog_dir / "compass_audit.jpg")
                break

        # 4. Optional backup of processed folder to Google Drive (VidX_Analysis/<video_id>/)
        if drive_backup_root_id:
            mk_out = _run_gdrive(["mutate", "mkdir", video_id, "--parent", drive_backup_root_id, "--json"])
            vid_drive_id = json.loads(mk_out)["id"]
            for artifact_file in sorted(vid_catalog_dir.iterdir()):
                if artifact_file.is_file():
                    _run_gdrive(["mutate", "upload", str(artifact_file), "--parent", vid_drive_id])
            metadata["drive_backup_folder_id"] = vid_drive_id
            meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        log_cost(
            catalog_root.parent / "cost_ledger.jsonl",
            stage="m08_drive_batch",
            provider="local_m4_pro",
            operation=f"process_{video_id}",
            wall_sec=time.perf_counter() - t0,
            metadata={"events": len(intel_m.shots), "backed_up_to_drive": bool(drive_backup_root_id)},
        )
        return metadata
    finally:
        # 5. ALWAYS delete heavy raw & temporary video files locally after processing!
        shutil.rmtree(work_dir, ignore_errors=True)


def run_drive_batch_catalog(
    originals_folder_id: str,
    project_dir: Path,
    *,
    max_files: int = 3,
    workers: int = 2,
    drive_backup_root_id: Optional[str] = None,
) -> Path:
    """Download, analyze, back up to Drive, and clean up raw videos in parallel batches."""
    catalog_root = project_dir / "catalog"
    tmp_root = project_dir / "_tmp_raw"
    catalog_root.mkdir(parents=True, exist_ok=True)

    folders = list_drive_originals(originals_folder_id, limit=max_files)[:max_files]
    results: list[dict] = []

    with ThreadPoolExecutor(max_workers=max(1, min(workers, 10))) as pool:
        futures = [
            pool.submit(_process_single_drive_video, f, catalog_root, tmp_root, drive_backup_root_id)
            for f in folders
        ]
        for fut in as_completed(futures):
            results.append(fut.result())

    # Clean up empty _tmp_raw directory
    shutil.rmtree(tmp_root, ignore_errors=True)

    # Rebuild combined master_index.json from ALL local per-video catalog folders
    all_videos = []
    for sub in sorted(catalog_root.iterdir()):
        if not sub.is_dir():
            continue
        mp = sub / "metadata.json"
        tp = sub / "timeline_analysis.json"
        if mp.exists() and tp.exists():
            meta = json.loads(mp.read_text(encoding="utf-8"))
            tl = json.loads(tp.read_text(encoding="utf-8"))
            all_videos.append({"metadata": meta, "timeline": tl})

    master_path = catalog_root / "master_index.json"
    master_doc = {
        "schema_version": "1.0",
        "project": project_dir.name,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "total_videos": len(all_videos),
        "videos": all_videos,
    }
    master_path.write_text(json.dumps(master_doc, indent=2), encoding="utf-8")
    return master_path
