"""One-shot, text-level v1 -> v2 upgrade of explainer_plan.yaml (keeps every comment and every narration byte)."""
import re
import sys
from pathlib import Path

P = Path(__file__).resolve().parents[2] / "explainer_plan.yaml"
src = P.read_text(encoding="utf-8")
if "\nversion: 2\n" in src:
    sys.exit("already upgraded")

def sub1(old: str, new: str) -> None:
    global src
    if src.count(old) != 1:
        sys.exit(f"anchor not unique/found ({src.count(old)}): {old[:70]!r}")
    src = src.replace(old, new)

# ---- header -------------------------------------------------------------------------------------------------------
sub1("# MomentIQ / VidX — Fully Animated Technical Explainer (single source of truth)",
     "# MomentIQ — Technical Explainer v2: metaphor, then proof (single source of truth)")
sub1("""#   uv run python projects/momentiq_tech_explainer/assemble_explainer.py --export-prompts   # veo_prompts.md
#   uv run python projects/momentiq_tech_explainer/assemble_explainer.py --plan-only        # timing table, no render
#   uv run python projects/momentiq_tech_explainer/assemble_explainer.py --vo draft         # stitcher test (`say` voice)
#   uv run python projects/momentiq_tech_explainer/assemble_explainer.py                    # real 1.10x Vishnu voice
""", """#   .venv/bin/python projects/momentiq_tech_explainer/assemble_explainer.py --lint            # schema + layout lint
#   .venv/bin/python projects/momentiq_tech_explainer/assemble_explainer.py --plan-only       # frozen timeline table
#   .venv/bin/python projects/momentiq_tech_explainer/assemble_explainer.py --export-prompts  # veo_prompts.md
#   .venv/bin/python projects/momentiq_tech_explainer/assemble_explainer.py --vo draft --allow-stubs   # stub smoke build
#   .venv/bin/python projects/momentiq_tech_explainer/assemble_explainer.py --integrate       # real A + B inputs
#
# v2: every scene is "metaphor, then proof": >= `layout.act_a_min_sec` of clean Veo plate, then a rounded proof window
# (`inserts`) plays a diagram / real footage / real pipeline output while callouts rise on the right.  One continuous
# circular presenter layer (Track A) is composited on top of the finished scene chain, never baked into a scene.
""")
sub1("slug: momentiq_tech_explainer\n", "slug: momentiq_tech_explainer\nversion: 2\n")

# ---- global v2 blocks -----------------------------------------------------------------------------------------------
V2_BLOCKS = '''layout:
  stage: {x: 64, y: 188, w: 1040, h: 585, radius: 28}
  pip: {x: 696, y: 554, w: 432, h: 243, radius: 18}
  callouts: {x: 1176, top: 128, w: 680, max_bottom: 650, max_visible: 3}
  act_a_min_sec: 3.0                  # clean Veo plate before the first proof window

presenter:
  manifest: presenter/out/presenter_manifest.json
  dock: {cx: 1708, cy: 822, d: 296}
  hero: {cx: 1500, cy: 470, d: 440}
  chip: "VISHNU · AI LIP-SYNC"
  ease_sec: 0.6
  fade_in: {at_sec: 0.3, dur_sec: 0.4}
  keys:                               # scene id + narration fraction (-1.0 = scene start) -> state, eased over ease_sec
    - {scene: scene_01, at: -1.0, state: hero}
    - {scene: scene_01, at: 0.08, state: dock}
    - {scene: scene_07, at: 0.06, state: hero}
    - {scene: scene_07, at: 0.25, state: dock}
  fade_out_before_end_sec: 1.2

inserts:
  manifest: inserts/out/manifest.json
  required_tier: P0

'''
sub1("rail_labels: [HOOK,", V2_BLOCKS + "rail_labels: [HOOK,")

sub1('  model: "Veo 3.1 (Google Flow) · 16:9 landscape · 8 s · 1 output per prompt · download 1080p"\n',
     '  model: "Veo 3.1 (Google Flow) · 16:9 landscape · 8 s · 1 output per prompt · download 1080p"\n'
     '  tiers: {P0: [scene_01, scene_02, scene_10], P1: [scene_09, scene_03, scene_08], P2: [scene_04, scene_05, scene_06, scene_07]}\n')
sub1("    of focus and uncluttered.\n", "    of focus and uncluttered. The lower-right corner of the frame stays empty and dark.\n")

# ---- per scene ------------------------------------------------------------------------------------------------------
def ins(rows, compact=False, extra=""):
    out = ""
    if compact:
        out += "    callout_style: compact\n"
    out += extra
    out += "    inserts:\n"
    for iid, a, b, slot, tier in rows:
        out += f"      - {{id: {iid}, from: {a:.2f}, to: {b:.2f}, slot: {slot}, tier: {tier}}}\n"
    return out

SCENES = {
    "scene_01": ins([("R01_ride_montage", .12, .46, "stage", "P1"), ("R01b_raw_fisheye_pip", .50, .84, "pip", "P2"),
                     ("D00_pipeline_overview", .86, 1.0, "stage", "P0")]),
    "scene_02": ins([("R02_raw_dual_fisheye", .20, .54, "stage", "P0"), ("S02_drive_audit_and_disk", .55, .79, "stage", "P2"),
                     ("D00b_local_only_rail", .80, 1.0, "stage", "P2")], compact=True),
    "scene_03": ins([("R03a_lens_order_ab", .16, .50, "stage", "P1"), ("D01_phase1_lens_gyro", .51, .70, "stage", "P0"),
                     ("R03b_raw_vs_leveled_4angle", .71, 1.0, "stage", "P0")]),
    "scene_04": ins([("R04_four_direction_scan", .16, .58, "stage", "P0"), ("D02_phase2_rolling_crawl", .59, 1.0, "stage", "P0")], compact=True),
    "scene_05": ins([("D03_phase3_asr_vlm", .14, .30, "stage", "P0"), ("R05a_whisper_dialogue", .31, .54, "stage", "P1"),
                     ("R05b_vlm_grounding", .55, .83, "stage", "P0"), ("S05_sqlite_query", .85, 1.0, "stage", "P2")]),
    "scene_06": ins([("S06_story_yaml", .14, .47, "stage", "P1"), ("D04_phase4_compiler", .48, .65, "stage", "P0"),
                     ("R06_yaml_to_shot_chechi", .66, 1.0, "stage", "P0")]),
    "scene_07": ins([("D05_phase5_voice_master", .34, .60, "stage", "P0"), ("R07_ducking_and_lufs", .61, 1.0, "stage", "P1")],
                    extra='''    presenter_labels:                  # reveal beside the hero presenter; gone before it docks
      - {at: 0.09, until: 0.25, tag: "VOICE", text: "Qwen3-TTS clone"}
      - {at: 0.14, until: 0.25, tag: "LIPS", text: "Wav2Lip, driven by that clone"}
      - {at: 0.19, until: 0.25, tag: "FACE", text: "15 s of my own YouTube video"}
'''),
    "scene_08": ins([("D06_phase6_gates", .12, .47, "stage", "P0"), ("S08_gate_summary_and_packet", .48, 1.0, "stage", "P1")], compact=True),
    "scene_09": ins([("R09_film_sizzle", .18, .60, "stage", "P0"), ("R09b_grade_before_after", .62, .96, "stage", "P0")]),
    "scene_10": ins([("S10_cost_ledger", .13, .30, "stage", "P1"), ("D07_open_stack", .31, .47, "stage", "P2"),
                     ("R10_memories_montage", .60, .97, "stage", "P1")]),
}
for sid, block in SCENES.items():
    m = re.search(rf"\n  - id: {sid}\n.*?\n    veo:\n", src, flags=re.S)
    if not m:
        sys.exit(f"scene not found {sid}")
    end = m.end() - len("    veo:\n")
    src = src[:end] + block + src[end:]

# ---- copy / brand / facts fixes ---------------------------------------------------------------------------------------
sub1('tag: "MomentIQ / VidX", title: "An AI director, not an editor"', 'tag: "MomentIQ", title: "An AI director, not an editor"')
sub1('Closed vocabulary: road_ahead, rider_selfie, wildlife, camp_night.', 'Captions and grounding verdicts for every shot.')
sub1('tag: "query: {role, date, people_min}"', 'tag: "shot_window_index.sqlite · 735 windows"')
# stat moves
sub1('stat: {at: 0.50, kind: number, from: 0.0, to: 200.66,', 'stat: {at: 0.50, until: 0.84, kind: number, from: 0.0, to: 200.66,')
sub1('stat: {at: 0.30, kind: mmss, from: 0.0, to: 1123.6,', 'stat: {at: 0.30, slot: column, kind: mmss, from: 0.0, to: 1123.6,')
sub1('stat: {at: 0.07, kind: static, text: "$0.00"', 'stat: {at: 0.05, until: 0.12, kind: static, text: "$0.00"')
# headlines that would wrap to two lines now run into the 585 px proof stage: same words, one line
sub1('headline: "353 files of fisheye circles, and a nearly full laptop."', 'headline: "353 files. One nearly full laptop."')
sub1('subline: "One rule: everything runs locally."', 'subline: "Every clip is two fisheye circles. One rule: everything runs locally."')
sub1('headline: "An 18-minute, six-chapter documentary."', 'headline: "An 18-minute documentary."')
sub1('subline: "Narrated, scored and colour graded on one laptop."', 'subline: "Six chapters, narrated, scored and colour graded on one laptop."')
# veo: extend modes, timing clauses, wording sync with the diagrams
src = src.replace("      extend: pingpong\n", "      extend: ambient\n")
sub1("in a cross formation, each showing", "in a two-by-two grid formation, each showing")
CLAUSE_A = " The main action plays out clearly in the first four seconds and then continues as gentle, loopable motion."
CLAUSE_H = " The main action completes within the first five seconds, then the scene settles into a slow, almost still hold."
for sid in SCENES:
    m = re.search(rf"\n  - id: {sid}\n.*?\n      prompt: >-\n(.*?)(?=\n\n|\n  # ---)", src, flags=re.S)
    body = m.group(1)
    clause = CLAUSE_H if sid in ("scene_08", "scene_09", "scene_10") else CLAUSE_A
    new_body = body.rstrip("\n") + "\n        " + clause.strip()
    src = src[:m.start(1)] + new_body + src[m.end(1):]

# facts
src = src.rstrip("\n") + '''
  - {claim: "735 shot windows, 2,940 directions in the index", source: "03_intel/shot_window_index.sqlite (read-only, immutable=1), counted 2026-12-26"}
  - {claim: "On-screen presenter is an AI lip-sync of Vishnu (Wav2Lip driven by the cloned narration), reference from YouTube 0M7NYwJRL5E", source: "presenter/out/presenter_manifest.json (Track A); disclosed on screen in scene 07 and on the chip"}
  - {claim: "Proof inserts show real footage and verbatim pipeline output with provenance", source: "inserts/out/manifest.json (Track B); each real/screen insert lists its source files"}
'''
P.write_text(src, encoding="utf-8")
print("ok")
