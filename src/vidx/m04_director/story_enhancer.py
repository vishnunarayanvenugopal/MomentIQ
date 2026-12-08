"""Interactive User Story Outline Analyzer & Enhancer ($0.00 GCP Cost).

Takes a user's rough story outline (1 sentence, bullet list, or narrative draft) +
the timestamped MediaIndex / Master Catalog and:
1. Matches the user's story beats against real captured shots, conversations, locations, and timestamps.
2. Enhances the user's story into 3 distinct, footage-grounded Storyline Proposals
   (Conversation-First Vlog, High-Retention Hook Reel, and Atmospheric Hybrid Film).
3. Selects matching background music moods and writes `enhanced_story_proposals.md` + `.json`.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from vidx.core.schemas import MediaIndex, StoryCard
from vidx.m03_intel.deep_local_context import _extract_json_object
from vidx.m05_audio.music_gen import select_matching_music_mood


def _concise_outline_tag(user_outline: str, max_words: int = 6) -> str:
    words = [w for w in user_outline.strip().split() if w]
    return " ".join(words[:max_words]).rstrip(".,;:-—")


class EnhancedStoryVariant(BaseModel):
    variant_id: str
    title: str
    format_preset: Literal["youtube_vlog_16x9", "insta_reel_9x16"]
    how_it_enhances_your_outline: str
    opening_hook: str
    narrative_arc: list[str] = Field(default_factory=list)
    matched_music_mood: str
    matched_music_bpm: float
    conversation_strategy: str
    recommended_shot_ids: list[str] = Field(default_factory=list)
    bonus_footage_discoveries: list[str] = Field(default_factory=list)


class StoryEnhancementReport(BaseModel):
    project: str
    user_original_outline: str
    footage_overview: str
    conversations_found: int
    variants: list[EnhancedStoryVariant] = Field(default_factory=list)


def enhance_user_story_outline(
    media_index: MediaIndex,
    user_outline: str,
    project_dir: Path,
    *,
    use_local_llm: bool = False,
    model_id: str = "mlx-community/Qwen3-VL-4B-Instruct-4bit",
) -> StoryEnhancementReport:
    """Analyze user's story outline against indexed footage and propose 3 enhanced storylines."""
    plan_dir = project_dir / "04_plan"
    plan_dir.mkdir(parents=True, exist_ok=True)

    conv_shots = [s for s in media_index.shots if s.audio.regime in {"SPEECH_PRIMARY", "SPEECH_MIXED"}]
    action_shots = [s for s in media_index.shots if s.narrative_role in {"hook_candidate", "b_roll_action"}]
    reaction_shots = [s for s in media_index.shots if s.view_role == "rear_selfie" or s.narrative_role == "reaction"]
    top_shots = sorted(media_index.shots, key=lambda s: (-s.interest_score, s.start_sec))

    env_tags = [s.visual_summary for s in media_index.shots]
    vlog_mood, vlog_bpm = select_matching_music_mood(
        has_conversation=len(conv_shots) > 0,
        environment_tags=env_tags,
        storyline_text=user_outline,
    )
    reel_mood, reel_bpm = select_matching_music_mood(
        has_conversation=False,
        environment_tags=env_tags,
        storyline_text=f"{user_outline} ride action",
    )
    chill_mood, chill_bpm = select_matching_music_mood(
        has_conversation=len(conv_shots) > 0,
        environment_tags=["festive", "scenic", *env_tags],
        storyline_text=user_outline,
    )

    llm_hook_override: str | None = None
    if use_local_llm:
        try:
            from mlx_vlm import generate, load  # type: ignore[import-not-found]
            from mlx_vlm.prompt_utils import apply_chat_template  # type: ignore[import-not-found]

            model, processor = load(model_id)
            catalog_digest = [
                {
                    "shot_id": s.shot_id,
                    "angle": s.view_role,
                    "window": f"{s.start_sec:.1f}-{s.end_sec:.1f}s",
                    "what": s.visual_summary[:100],
                    "speech": s.audio.transcript[:80] if s.audio.transcript else None,
                }
                for s in top_shots[:14]
            ]
            prompt = (
                f"User's rough story outline: {user_outline}\n"
                f"Available footage digest: {json.dumps(catalog_digest)}\n"
                'Return ONLY JSON: {"enhanced_hook": "1 punchy opening hook line enhancing the user outline"}'
            )
            formatted = apply_chat_template(processor, model.config, prompt, num_images=0)
            out = generate(model, processor, formatted, [], max_tokens=180, temp=0.2, verbose=False)
            raw = out.text if hasattr(out, "text") else str(out)
            llm_hook_override = str(_extract_json_object(raw).get("enhanced_hook") or "") or None
            del model, processor
            gc.collect()
        except Exception:  # noqa: BLE001
            llm_hook_override = None

    conv_note = (
        f"Preserves {len(conv_shots)} real conversation segment(s) with word/phrase-timed captions & ducks `{vlog_mood}` (-14 dB)."
        if conv_shots
        else f"No spoken dialogue detected -> adds sparse grounded Voiceover bridges & ducks `{vlog_mood}` (-14 dB) under VO."
    )

    bonus = []
    if len({s.view_role for s in media_index.shots}) >= 3:
        bonus.append("Multi-angle 360° coverage found: can intercut Front POV, Rider Selfie reaction, and Side Overtake views seamlessly.")
    if conv_shots:
        bonus.append(f'Real spoken conversation captured ("{conv_shots[0].audio.transcript[:60]}...") — anchored as authentic emotional spine.')
    if action_shots:
        bonus.append(f"High-motion action moments ({', '.join(s.shot_id for s in action_shots[:3])}) discovered for pattern-interrupt pacing.")

    short_tag = _concise_outline_tag(user_outline, max_words=6)
    variants = [
        EnhancedStoryVariant(
            variant_id="v1_authentic_story_vlog",
            title=f"Enhanced Story Vlog — {short_tag}",
            format_preset="youtube_vlog_16x9",
            how_it_enhances_your_outline=(
                "Expands your outline into a 3-act narrative (Cold Open Teaser -> Authentic Journey & Conversations -> Atmospheric Payoff), "
                "prioritizing real recorded voices first and weaving multi-cam reaction cutaways."
            ),
            opening_hook=llm_hook_override or f'Cold open on strongest visual beat ({top_shots[0].shot_id if top_shots else "s_0001"}) before revealing the journey.',
            narrative_arc=[
                "Act 1 (0-20%): Cold-open hook + establishing mood & departure",
                "Act 2 (20-75%): Real conversations (if present) + multi-angle POV/reaction progression",
                "Act 3 (75-100%): Peak visual reveal + music swell close",
            ],
            matched_music_mood=vlog_mood,
            matched_music_bpm=vlog_bpm,
            conversation_strategy=conv_note,
            recommended_shot_ids=[s.shot_id for s in (conv_shots + top_shots)[:8]],
            bonus_footage_discoveries=bonus,
        ),
        EnhancedStoryVariant(
            variant_id="v2_hook_first_reel",
            title=f"Viral Hook Reel — {short_tag}",
            format_preset="insta_reel_9x16",
            how_it_enhances_your_outline=(
                "Flips your outline climax-first (0.0-2.0s visual jolt + curiosity caption), then snaps fast 1.5-bar multi-angle cuts "
                f"directly onto `{reel_mood}` ({reel_bpm} BPM) downbeats."
            ),
            opening_hook=llm_hook_override or "Climax-first 2s visual/conversation hook with bold amber title pill",
            narrative_arc=[
                "0-3s: Climax hook + curiosity gap caption",
                "3-14s: Rapid beat-synced Front POV <-> Rider <-> Side Action swaps",
                "14-20s: Payoff + loop-friendly closing frame",
            ],
            matched_music_mood=reel_mood,
            matched_music_bpm=reel_bpm,
            conversation_strategy="Keeps punchiest real spoken quote (or 2 short VO lines) with pill captions & ducked beat.",
            recommended_shot_ids=[s.shot_id for s in (action_shots + reaction_shots + top_shots)[:6]],
            bonus_footage_discoveries=bonus,
        ),
        EnhancedStoryVariant(
            variant_id="v3_pure_cinema_and_real_voice",
            title=f"Pure Cinema & Real Moments — {short_tag}",
            format_preset="youtube_vlog_16x9",
            how_it_enhances_your_outline=(
                "Zero AI voiceover: lets only your real recorded conversations, natural road/crowd ambience, "
                f"minimal on-screen story captions, and `{chill_mood}` ({chill_bpm} BPM) carry your outline organically."
            ),
            opening_hook="Natural diegetic sound pre-lap (J-cut) into wide establishing frame",
            narrative_arc=[
                "Opening: Ambient sound swell + minimal location/time stamp",
                "Middle: Unhurried scenic & real-conversation moments",
                "Ending: Quiet reflective visual hold",
            ],
            matched_music_mood=chill_mood,
            matched_music_bpm=chill_bpm,
            conversation_strategy="100% real voice & ambience only (AI voiceover disabled).",
            recommended_shot_ids=[s.shot_id for s in top_shots[:6]],
            bonus_footage_discoveries=bonus,
        ),
    ]

    report = StoryEnhancementReport(
        project=media_index.project,
        user_original_outline=user_outline,
        footage_overview=f"{len(media_index.shots)} indexed shots across {len(media_index.scene_clusters)} scene cluster(s)",
        conversations_found=len(conv_shots),
        variants=variants,
    )
    (plan_dir / "enhanced_storylines.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")

    md_lines = [
        f"# AI Story Co-Creator — Enhanced Storylines for `{media_index.project}`",
        f"- **Your Original Outline**: *\"{user_outline}\"*",
        f"- **Footage Analyzed**: {report.footage_overview} · **Real Conversation Shots Found**: `{len(conv_shots)}`",
        "",
    ]
    for idx, v in enumerate(variants, start=1):
        md_lines += [
            f"## Option {idx}: {v.title} (`{v.format_preset}`)",
            f"- **How AI Enhanced Your Story**: {v.how_it_enhances_your_outline}",
            f"- **Opening Hook**: {v.opening_hook}",
            f"- **Matched Background Music**: `{v.matched_music_mood}` (`{v.matched_music_bpm} BPM`)",
            f"- **Voice & Caption Strategy**: {v.conversation_strategy}",
            f"- **Narrative Arc**: {' → '.join(v.narrative_arc)}",
            f"- **Selected Shots**: `{', '.join(v.recommended_shot_ids)}`",
            "",
        ]
    (plan_dir / "enhanced_storylines.md").write_text("\n".join(md_lines), encoding="utf-8")
    return report


def variant_to_story_card(variant: EnhancedStoryVariant) -> StoryCard:
    """Convert a chosen EnhancedStoryVariant into a StoryCard ready for compile_edit_plan()."""
    return StoryCard(
        story_id=variant.variant_id,
        title=variant.title,
        format_preset=variant.format_preset,
        creative_identity=variant.matched_music_mood,
        premise=f"{variant.how_it_enhances_your_outline} {variant.opening_hook}",
        opening_hook=variant.opening_hook,
        target_duration_sec=20.0 if variant.format_preset == "insta_reel_9x16" else 28.0,
        weighted_score=0.94,
        selected_shot_ids=variant.recommended_shot_ids,
    )
