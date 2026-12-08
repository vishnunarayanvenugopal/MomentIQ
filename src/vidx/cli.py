"""VidX CLI — Standalone commands for each modular phase + human feedback calibration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
import yaml
from rich.console import Console
from rich.table import Table

from vidx.core.cost_guard import estimate_gcp_contact_sheet_cost
from vidx.core.schemas import (
    AspectPreset,
    FlatManifest,
    IngestManifest,
    MediaIndex,
    ReframeFeedbackEntry,
    TriageFeedbackEntry,
    TriageManifest,
)
from vidx.m01_ingest.ingest import ingest_directory
from vidx.m01_reframe.reframe import DEFAULT_PRESET_PATH, run_reframe_pipeline
from vidx.m02_triage.triage import run_triage_pipeline
from vidx.m03_intel.intel import run_intel_pipeline
from vidx.m04_director.director import compile_edit_plan, generate_story_deck, write_storyline_sample_markdown
from vidx.m04_director.story_enhancer import enhance_user_story_outline, variant_to_story_card
from vidx.m05_audio.audio import run_audio_pipeline
from vidx.m06_render.render import run_render_pipeline
from vidx.m07_verify.verify import run_verify_pipeline, write_end_to_end_evaluation_report
from vidx.m08_catalog.csv_feedback import (
    export_shot_timeline_catalog_csv,
    export_storyline_review_csv,
    export_video_understanding_csv,
    import_storyline_feedback_csv,
)
from vidx.m08_catalog.drive_batch import run_drive_batch_catalog

app = typer.Typer(help="VidX — Modular AI Video Pipeline CLI")
console = Console()

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
PROJECTS_ROOT = WORKSPACE_ROOT / "projects"


def _parse_aspects(aspects_csv: str) -> list[AspectPreset]:
    return [AspectPreset(a.strip()) for a in aspects_csv.split(",") if a.strip()]


@app.command("ingest")
def cmd_ingest(
    input_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Folder containing raw videos"),
    project: str = typer.Option("demo", "--project", "-p", help="Project name under projects/"),
) -> None:
    """Phase 1A: Ingest local media, pair .insv/.lrv, detect projections, and write manifest.json."""
    project_dir = PROJECTS_ROOT / project
    manifest = ingest_directory(input_dir, project_dir, project)

    table = Table(title=f"Phase 1A Ingest — {project} ({len(manifest.assets)} assets)")
    table.add_column("Asset ID")
    table.add_column("Filename")
    table.add_column("Projection")
    table.add_column("Res / FPS")
    table.add_column("Dur (s)")
    table.add_column("Proxy Paired")
    for a in manifest.assets:
        table.add_row(
            a.asset_id,
            a.filename,
            a.projection_type.value,
            f"{a.width}x{a.height} @ {a.fps}",
            f"{a.duration_sec:.1f}",
            "Yes" if a.proxy_local_path else "No",
        )
    console.print(table)


@app.command("reframe")
def cmd_reframe(
    project: str = typer.Option("demo", "--project", "-p", help="Project name under projects/"),
    aspects: str = typer.Option("16:9", "--aspects", "-a", help="Comma-separated aspects: 16:9,9:16"),
    preset: Optional[Path] = typer.Option(None, "--preset", help="Optional custom reframe_presets.yaml"),
) -> None:
    """Phase 1B: Discover multi-directional best views on 360 clips & extract flat streams."""
    project_dir = PROJECTS_ROOT / project
    ingest_path = project_dir / "00_ingest" / "manifest.json"
    if not ingest_path.exists():
        raise typer.BadParameter(f"Missing {ingest_path}. Run `vidx ingest` first.")

    ingest_manifest = IngestManifest.model_validate_json(ingest_path.read_text(encoding="utf-8"))
    flat_manifest = run_reframe_pipeline(
        ingest_manifest,
        project_dir,
        aspects=_parse_aspects(aspects),
        preset_path=preset,
    )

    table = Table(title=f"Phase 1B Flat Streams — {project} ({len(flat_manifest.flat_streams)} streams)")
    table.add_column("Stream ID")
    table.add_column("Sync Group")
    table.add_column("View Role")
    table.add_column("Aspect")
    table.add_column("Window (s)")
    table.add_column("Score")
    for fs in flat_manifest.flat_streams:
        score_val = fs.quality_scores.get("composite", fs.quality_scores.get("passthrough", 0.0))
        table.add_row(
            fs.stream_id,
            fs.sync_group_id,
            fs.view_role,
            fs.aspect.value,
            f"{fs.time_window[0]:.1f}-{fs.time_window[1]:.1f}",
            f"{score_val:.2f}",
        )
    console.print(table)
    for aid, sheet in flat_manifest.compass_audit_sheets.items():
        console.print(f"[green]Compass Audit Sheet ({aid}):[/green] {sheet}")


@app.command("phase1")
def cmd_phase1(
    input_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Folder containing raw videos"),
    project: str = typer.Option("demo", "--project", "-p", help="Project name under projects/"),
    aspects: str = typer.Option("16:9,9:16", "--aspects", "-a", help="Comma-separated aspects: 16:9,9:16"),
) -> None:
    """Run full Phase 1 (1A Ingest + 1B Multi-View Flat Extraction) end-to-end."""
    cmd_ingest(input_dir=input_dir, project=project)
    cmd_reframe(project=project, aspects=aspects, preset=None)


@app.command("reframe-feedback")
def cmd_reframe_feedback(
    project: str = typer.Option("demo", "--project", "-p"),
    asset_id: str = typer.Option(..., "--asset-id"),
    action: str = typer.Option(..., "--action", help="adjust_fov | adjust_pitch | add_angle | drop_angle | save_mount_profile"),
    direction_name: Optional[str] = typer.Option(None, "--direction"),
    h_fov: Optional[float] = typer.Option(None, "--h-fov"),
    pitch_delta: Optional[float] = typer.Option(None, "--pitch-delta"),
    note: str = typer.Option("", "--note"),
    preset_path: Path = typer.Option(DEFAULT_PRESET_PATH, "--preset"),
) -> None:
    """Record human evaluation feedback for Phase 1 & calibrate reframe_presets.yaml."""
    entry = ReframeFeedbackEntry(
        project=project,
        asset_id=asset_id,
        action=action,  # type: ignore[arg-type]
        direction_name=direction_name,
        h_fov=h_fov,
        pitch_delta=pitch_delta,
        note=note,
    )
    dataset_path = WORKSPACE_ROOT / "datasets" / "sft_reframe.jsonl"
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    with dataset_path.open("a", encoding="utf-8") as f:
        f.write(entry.model_dump_json() + "\n")

    # Apply immediate calibration to reframe_presets.yaml when applicable
    if preset_path.exists() and (action in {"adjust_fov", "adjust_pitch"}):
        cfg = yaml.safe_load(preset_path.read_text(encoding="utf-8"))
        if action == "adjust_fov" and h_fov is not None:
            cfg["aspects"]["16:9"]["h_fov"] = float(h_fov)
        elif action == "adjust_pitch" and pitch_delta is not None and direction_name:
            for d in cfg.get("compass_directions", []):
                if d["name"] == direction_name:
                    d["pitch"] = round(float(d.get("pitch", 0.0)) + float(pitch_delta), 2)
        preset_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        console.print(f"[cyan]Calibrated {preset_path} and logged feedback to {dataset_path}[/cyan]")
    else:
        console.print(f"[cyan]Logged feedback to {dataset_path}[/cyan]")


@app.command("triage")
def cmd_triage(
    project: str = typer.Option("demo", "--project", "-p", help="Project name under projects/"),
    aspect: str = typer.Option("16:9", "--aspect", "-a", help="Canonical aspect to triage (16:9 or 9:16)"),
    config: Optional[Path] = typer.Option(None, "--config", help="Optional triage_calibration.yaml"),
) -> None:
    """Phase 2: Split flat streams into atomic shots, run VQA quarantine, and build contact sheets."""
    project_dir = PROJECTS_ROOT / project
    flat_path = project_dir / "01_flat_streams" / "flat_manifest.json"
    if not flat_path.exists():
        raise typer.BadParameter(f"Missing {flat_path}. Run `vidx phase1` first.")

    flat_manifest = FlatManifest.model_validate_json(flat_path.read_text(encoding="utf-8"))
    triage_manifest = run_triage_pipeline(
        flat_manifest,
        project_dir,
        aspect_filter=AspectPreset(aspect),
        config_path=config,
    )

    kept = [s for s in triage_manifest.shots if s.status == "kept"]
    quar = [s for s in triage_manifest.shots if s.status == "quarantined"]
    table = Table(title=f"Phase 2 Triage — {project} ({len(kept)} kept, {len(quar)} quarantined)")
    table.add_column("Shot ID")
    table.add_column("View Role")
    table.add_column("Window (s)")
    table.add_column("VQA")
    table.add_column("Motion")
    table.add_column("Status")
    for s in triage_manifest.shots:
        status_str = "kept" if s.status == "kept" else f"quarantined ({s.quarantine_reason})"
        table.add_row(
            s.shot_id,
            s.view_role,
            f"{s.start_sec:.1f}-{s.end_sec:.1f}",
            f"{s.vqa.overall_vqa:.2f}",
            f"{s.vqa.motion_score:.2f}",
            status_str,
        )
    console.print(table)
    for sheet in triage_manifest.kept_contact_sheets:
        console.print(f"[green]Kept Contact Sheet:[/green] {sheet}")
    if triage_manifest.quarantine_contact_sheet:
        console.print(f"[red]Quarantine Sheet:[/red] {triage_manifest.quarantine_contact_sheet}")


@app.command("triage-feedback")
def cmd_triage_feedback(
    project: str = typer.Option("demo", "--project", "-p"),
    shot_id: str = typer.Option(..., "--shot-id"),
    action: str = typer.Option(..., "--action", help="rescue | drop"),
    reason: str = typer.Option("", "--reason"),
) -> None:
    """Rescue or drop a shot in shots.json and record feedback for threshold calibration."""
    project_dir = PROJECTS_ROOT / project
    shots_path = project_dir / "02_triage" / "shots.json"
    if not shots_path.exists():
        raise typer.BadParameter(f"Missing {shots_path}. Run `vidx triage` first.")

    manifest = TriageManifest.model_validate_json(shots_path.read_text(encoding="utf-8"))
    matched = False
    for s in manifest.shots:
        if s.shot_id == shot_id:
            matched = True
            if action == "rescue":
                s.status = "kept"
                s.quarantine_reason = None
            elif action == "drop":
                s.status = "quarantined"
                s.quarantine_reason = reason or "human_dropped"
            break
    if not matched:
        raise typer.BadParameter(f"Shot {shot_id} not found in {shots_path}")

    shots_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    entry = TriageFeedbackEntry(project=project, shot_id=shot_id, action=action, reason=reason)  # type: ignore[arg-type]
    ds_path = WORKSPACE_ROOT / "datasets" / "sft_triage.jsonl"
    ds_path.parent.mkdir(parents=True, exist_ok=True)
    with ds_path.open("a", encoding="utf-8") as f:
        f.write(entry.model_dump_json() + "\n")
    console.print(f"[cyan]Updated {shot_id} -> {action} in {shots_path} and logged to {ds_path}[/cyan]")


@app.command("run-from-triage")
def cmd_run_from_triage(
    project: str = typer.Option("bike_trip_real_v2", "--project", "-p"),
    storyline: str = typer.Option("Morning motorcycle highway ride with overtaking bikes", "--storyline", "-s"),
) -> None:
    """Run Phases 3 -> 4 -> 5 -> 6 -> 7 end-to-end on an already triaged project and emit Final AI Evaluation."""
    project_dir = PROJECTS_ROOT / project
    flat_manifest = FlatManifest.model_validate_json(
        (project_dir / "01_flat_streams" / "flat_manifest.json").read_text(encoding="utf-8")
    )
    triage_manifest = TriageManifest.model_validate_json(
        (project_dir / "02_triage" / "shots.json").read_text(encoding="utf-8")
    )

    console.print("[bold cyan]Phase 3: Running Media Intelligence...[/bold cyan]")
    media_index = run_intel_pipeline(flat_manifest, triage_manifest, project_dir)

    console.print("[bold cyan]Phase 4: Discovering Stories & Compiling Validated Edit Plans...[/bold cyan]")
    deck = generate_story_deck(media_index, storyline, project_dir)

    verify_reports = []
    for card in deck.cards:
        plan = compile_edit_plan(flat_manifest, media_index, card, project_dir)
        console.print(f"[bold cyan]Phase 5: Mastering Audio (-14 LUFS) for {plan.plan_id}...[/bold cyan]")
        audio_rep = run_audio_pipeline(plan, project_dir)

        console.print(f"[bold cyan]Phase 6: Rendering {plan.format_preset} ({plan.width}x{plan.height}) + .otio...[/bold cyan]")
        render_out = run_render_pipeline(plan, project_dir, master_audio_path=Path(audio_rep.master_audio_path))

        console.print(f"[bold cyan]Phase 7: Verifying {plan.plan_id}...[/bold cyan]")
        vrep = run_verify_pipeline(plan, render_out, project_dir)
        verify_reports.append(vrep)

    eval_md = write_end_to_end_evaluation_report(project_dir, verify_reports)
    table = Table(title=f"Final End-to-End Verification — {project}")
    table.add_column("Plan ID")
    table.add_column("Dur (Exp / Act)")
    table.add_column("Black Frames")
    table.add_column("LUFS / Peak")
    table.add_column("Status")
    for r in verify_reports:
        table.add_row(
            r.plan_id,
            f"{r.expected_duration_sec:.2f}s / {r.actual_duration_sec:.2f}s",
            str(r.black_frame_events),
            f"{r.integrated_lufs:.1f} / {r.true_peak_dbtp:.1f}",
            "[green]PASS[/green]" if r.passed else f"[red]FAIL: {r.defects}[/red]",
        )
    console.print(table)
    console.print(f"[green]Final Evaluation Report:[/green] {eval_md}")


@app.command("catalog-drive")
def cmd_catalog_drive(
    originals_folder_id: str = typer.Argument(..., help="Google Drive Originals folder ID"),
    project: str = typer.Option("bike_trip_catalog", "--project", "-p"),
    max_files: int = typer.Option(3, "--max-files", "-n", help="Number of Drive videos to process (up to 100+)"),
    workers: int = typer.Option(2, "--workers", "-w", help="Parallel download/process workers (1-10)"),
    backup_folder_id: Optional[str] = typer.Option(None, "--backup-folder-id", help="Optional Drive folder ID for VidX_Analysis backup"),
) -> None:
    """Download 1-10 Drive videos in parallel, analyze, back up to Drive, delete raw local files, and export storyline_review.csv."""
    project_dir = PROJECTS_ROOT / project
    master_path = run_drive_batch_catalog(
        originals_folder_id,
        project_dir,
        max_files=max_files,
        workers=workers,
        drive_backup_root_id=backup_folder_id,
    )
    csv_path = export_storyline_review_csv(master_path, project_dir / "storyline_review.csv")
    summary_csv = export_video_understanding_csv(master_path, project_dir / "video_understanding_summary.csv")
    console.print(f"[green]Master Index (local permanent):[/green] {master_path}")
    console.print(f"[green]Per-File Understanding CSV:[/green] {summary_csv}")
    console.print(f"[green]Editable Storyline Review CSV:[/green] {csv_path}")
    console.print("[cyan]Raw temporary videos deleted locally; processed catalog kept.[/cyan]")


@app.command("csv-feedback")
def cmd_csv_feedback(
    csv_path: Path = typer.Argument(..., exists=True, help="Human-edited storyline_review.csv"),
) -> None:
    """Import your edited storyline_review.csv and log fine-tuning pairs to datasets/sft_storyline_csv.jsonl."""
    sft_path = WORKSPACE_ROOT / "datasets" / "sft_storyline_csv.jsonl"
    res = import_storyline_feedback_csv(csv_path, sft_path)
    console.print(
        f"[green]Imported feedback:[/green] {res['approved_count']} kept, {res['dropped_count']} dropped -> logged to {sft_path}"
    )


@app.command("enrich-local")
def cmd_enrich_local(
    project: str = typer.Option("bike_trip_catalog", "--project", "-p"),
) -> None:
    """Run 100% local Apple Vision OCR + MLX-VLM (Qwen3-VL-4bit) deep context & episode clustering ($0.00 GCP)."""
    from vidx.m03_intel.deep_local_context import enrich_catalog_with_local_vlm

    project_dir = PROJECTS_ROOT / project
    catalog_root = project_dir / "catalog"
    master_path = catalog_root / "master_index.json"
    if not catalog_root.exists():
        raise typer.BadParameter(f"Missing catalog directory {catalog_root}")

    console.print("[bold cyan]Running 100% Local Apple Vision OCR + MLX-VLM ($0.00 GCP Cost)...[/bold cyan]")
    contexts = enrich_catalog_with_local_vlm(catalog_root)
    summary_csv = export_video_understanding_csv(master_path, project_dir / "video_understanding_summary.csv")
    shot_csv = export_shot_timeline_catalog_csv(master_path, project_dir / "shot_timeline_catalog.csv")
    story_csv = export_storyline_review_csv(master_path, project_dir / "storyline_review.csv")
    console.print(f"[green]Enriched {len(contexts)} videos locally ($0.00 GCP spend)![/green]")
    console.print(f"[green]Timestamped Shot-by-Shot Catalog CSV (for Story Planner & Cuts):[/green] {shot_csv}")
    console.print(f"[green]Updated Video Summary CSV:[/green] {summary_csv}")
    console.print(f"[green]Updated Storyline Review CSV:[/green] {story_csv}")


@app.command("estimate-gcp")
def cmd_estimate_gcp(
    num_videos: int = typer.Argument(..., help="Number of videos/contact sheets to estimate"),
    model: str = typer.Option("gemini-pro", "--model", "-m", help="gemini-pro | gemini-pro-batch | gemini-flash | gemini-flash-batch"),
) -> None:
    """Pre-flight GCP token & USD cost estimator (zero network calls)."""
    est = estimate_gcp_contact_sheet_cost(num_videos, model=model)
    console.print(f"[bold yellow]{est.format_summary()}[/bold yellow]")


@app.command("enhance-story")
def cmd_enhance_story(
    outline: str = typer.Option(..., "--outline", "-o", help="Your rough story outline or idea"),
    project: str = typer.Option("day1_sample_v3", "--project", "-p"),
    render_option: int = typer.Option(1, "--render-option", "-r", help="Which enhanced option (1-3) to render right away (0 = plan only)"),
    enable_whisper: bool = typer.Option(True, "--whisper/--no-whisper", help="Run local mlx-whisper to detect real conversations"),
    enable_vlm: bool = typer.Option(True, "--vlm/--no-vlm", help="Run local Apple Vision OCR + Qwen3-VL visual grounding"),
) -> None:
    """Analyze footage + conversations against YOUR story outline, propose 3 enhanced storylines, and render your chosen option."""
    project_dir = PROJECTS_ROOT / project
    flat_manifest = FlatManifest.model_validate_json(
        (project_dir / "01_flat_streams" / "flat_manifest.json").read_text(encoding="utf-8")
    )
    triage_manifest = TriageManifest.model_validate_json(
        (project_dir / "02_triage" / "shots.json").read_text(encoding="utf-8")
    )

    console.print("[bold cyan]1. Analyzing Conversations (mlx-whisper) & Visual Context (Qwen3-VL)...[/bold cyan]")
    media_index = run_intel_pipeline(
        flat_manifest,
        triage_manifest,
        project_dir,
        enable_whisper=enable_whisper,
        enable_local_vlm=enable_vlm,
    )

    console.print("[bold cyan]2. Enhancing Your Story Outline into 3 Director Options...[/bold cyan]")
    rep = enhance_user_story_outline(media_index, outline, project_dir, use_local_llm=enable_vlm)
    console.print(f"[green]Saved 3 Enhanced Storylines:[/green] {project_dir / '04_plan' / 'enhanced_storylines.md'}")

    if 1 <= render_option <= len(rep.variants):
        chosen = rep.variants[render_option - 1]
        card = variant_to_story_card(chosen)
        plan = compile_edit_plan(flat_manifest, media_index, card, project_dir, music_bpm=chosen.matched_music_bpm)
        if chosen.variant_id == "v3_pure_cinema_and_real_voice":
            plan.enable_auto_vo_when_silent = False
        audio_rep = run_audio_pipeline(plan, project_dir)
        write_storyline_sample_markdown(plan, project_dir / "04_plan" / f"{plan.plan_id}_storyline.md")
        render_out = run_render_pipeline(plan, project_dir, master_audio_path=Path(audio_rep.master_audio_path))
        vrep = run_verify_pipeline(plan, render_out, project_dir)
        console.print(
            f"[green]Rendered Option {render_option} ({chosen.matched_music_mood} @ {chosen.matched_music_bpm} BPM | TTS={audio_rep.tts_engine}):[/green] "
            f"{render_out.video_path} | QA={'PASS' if vrep.passed else vrep.defects}"
        )
