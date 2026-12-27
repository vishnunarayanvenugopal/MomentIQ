"""v0.8.3 storyteller TTS: authoritative scene_emotion, mood-target take selection, breaths/pauses, one-stretch / no-truncation
VO fitting, fail-closed clarity gate and sidecar provenance. All tests are headless (no neural model is loaded)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

import vidx.m05_audio.storyteller_tts as T

SR = 24000


def _harmonic(f0: float, dur: float, amp: float = 0.2, sr: int = SR, vib_st: float = 0.0) -> np.ndarray:
    t = np.arange(int(dur * sr)) / sr
    f = f0 * (2.0 ** ((vib_st * np.sin(2 * np.pi * 2.2 * t)) / 12.0))
    ph = 2 * np.pi * np.cumsum(f) / sr
    y = sum((amp / (k + 1)) * np.sin(k * ph + 0.3 * k) for k in range(1, 8))
    env = 0.55 + 0.45 * np.sin(2 * np.pi * 3.0 * t) ** 2
    return (y * env).astype(np.float32)


def _write(p: Path, y: np.ndarray, sr: int = SR) -> Path:
    wavfile.write(str(p), sr, np.clip(y * 32767.0, -32768, 32767).astype(np.int16))
    return p


# ---------------------------------------------------------------------------------------------------------------------
# 1. authoritative scene_emotion + whole-word keyword fallback
# ---------------------------------------------------------------------------------------------------------------------
def test_explicit_scene_emotion_is_authoritative_for_the_whole_beat() -> None:
    # Text screams "tea / chechi / tears" (warm) and "elephant" (hushed); the explicit emotion still wins.
    txt = "Chechi poured hot tea with tears in her eyes while an elephant stood nearby."
    assert T.infer_creator_mood(txt, explicit_emotion="gritty_tired_honesty") == "gritty_tired_honesty"
    assert T.infer_creator_mood(txt, explicit_emotion="hushed_awe") == "hushed_wonder_tension"  # legacy alias
    assert T.infer_creator_mood(txt, explicit_emotion="warm_heartfelt") == "warm_smiling_gratitude"
    assert T.infer_creator_mood(txt, explicit_emotion="calm_reflective") == "midnight_campfire_intimacy"
    # unknown explicit value falls back to the keyword matcher instead of crashing
    assert T.infer_creator_mood(txt, explicit_emotion="not_a_mood") == "warm_smiling_gratitude"


def test_keyword_fallback_uses_strict_word_boundaries() -> None:
    assert T.infer_creator_mood("Hot tea at the stall") == "warm_smiling_gratitude"
    # "tea" must NOT match inside "steaming"; "full" must NOT match inside "beautiful"/"carefully"
    assert T.infer_creator_mood("Fresh steaming dust everywhere") == "midnight_campfire_intimacy"  # default, no keyword hit
    assert T.infer_creator_mood("a beautiful view, carefully chosen") == "midnight_campfire_intimacy"
    assert T.infer_creator_mood("the bag was full") == "gritty_tired_honesty"
    # "police station" is no longer an euphoria keyword (seg_002 drunk-stranger hijack)
    assert T.infer_creator_mood("sealed inside a police station cover") == "midnight_campfire_intimacy"
    # "tea gardens" is a landscape cue, not a warm-tea cue
    assert T.infer_creator_mood("rolling tea gardens") == "open_road_euphoria"
    assert not any("police station" in rx.pattern for _, rx in T._MOOD_KEYWORD_RULES)


def test_mood_prosody_targets_match_the_brief() -> None:
    expect = {
        "hushed_wonder_tension": (148.0, (136.0, 158.0), 10.5, 8.5, (120.0, 138.0)),
        "gritty_tired_honesty": (150.0, (138.0, 160.0), 9.8, 8.2, (124.0, 142.0)),
        "midnight_campfire_intimacy": (158.0, (146.0, 168.0), 10.8, 8.8, (122.0, 138.0)),
        "warm_smiling_gratitude": (166.0, (154.0, 176.0), 11.8, 10.2, (128.0, 146.0)),
        "dawn_anticipation": (170.0, (158.0, 180.0), 11.8, 10.0, (134.0, 150.0)),
        "open_road_euphoria": (176.0, (164.0, 185.0), 12.6, 11.0, (140.0, 158.0)),
    }
    assert set(T._MOOD_PROSODY_TARGETS) == set(expect)
    for mood, (f0, rng, span, min_span, wpm) in expect.items():
        tg = T._MOOD_PROSODY_TARGETS[mood]
        assert (tg["f0_target"], tg["f0_range"], tg["span_target"], tg["min_span"], tg["wpm_range"]) == (f0, rng, span, min_span, wpm)


# ---------------------------------------------------------------------------------------------------------------------
# 2. mood-target take selection
# ---------------------------------------------------------------------------------------------------------------------
def _dist(mood: str, f0: float, span: float, wpm: float, jump: float = 6.0, words: int = 12) -> float:
    return T.mood_target_distance(mood, f0_med_hz=f0, span_st=span, wpm=wpm, max_jump_st=jump, n_words=words)


def test_target_distance_kills_the_known_failure_modes() -> None:
    # gritty 5.26 st monotone vs an expressive in-band take
    assert _dist("gritty_tired_honesty", 150, 9.8, 132) < _dist("gritty_tired_honesty", 150, 5.26, 132) - 3.0
    # campfire 189 Hz spike
    assert _dist("midnight_campfire_intimacy", 158, 10.8, 130) < _dist("midnight_campfire_intimacy", 189, 12.0, 130) - 3.0
    # euphoria 190.5 Hz strain
    assert _dist("open_road_euphoria", 176, 12.6, 148) < _dist("open_road_euphoria", 190.5, 14.0, 148) - 3.0
    # octave jump > 16.5 st and abnormal duration (looped / truncated take)
    assert _dist("hushed_wonder_tension", 148, 10.5, 128, jump=20.0) > _dist("hushed_wonder_tension", 148, 10.5, 128) + 4.0
    assert _dist("hushed_wonder_tension", 148, 10.5, 60.0) > _dist("hushed_wonder_tension", 148, 10.5, 128) + 10.0
    # the old variance-maximiser would have preferred the wide, squeaky take; the new distance must not
    assert _dist("hushed_wonder_tension", 148, 10.0, 128) < _dist("hushed_wonder_tension", 187, 18.0, 128)


def test_target_distance_is_minimal_at_the_target_and_short_chunks_are_not_f0_scored_hard() -> None:
    for mood, tg in T._MOOD_PROSODY_TARGETS.items():
        wpm_mid = sum(tg["wpm_range"]) / 2
        assert _dist(mood, tg["f0_target"], tg["span_target"], wpm_mid) == pytest.approx(0.0, abs=1e-6)
    # a one-word sting ("Wrong.") has meaningless span: only gross abnormality should be punished
    assert T.mood_target_distance("open_road_euphoria", f0_med_hz=140, span_st=1.0, wpm=90, max_jump_st=3, n_words=1) < 3.0


def test_best_of_n_take_is_the_one_closest_to_the_mood_target(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(T, "_clarity_hit_ratio", lambda *_a, **_k: 0.95)
    f0_by_take = {0: 192.0, 1: 148.0, 2: 117.0}  # squeaky / on-target / too low (hushed target 148 Hz)
    calls: list[float] = []

    def gen_take(_txt: str, temp: float, _seed: int, _max_tokens: int) -> np.ndarray:
        calls.append(temp)
        k = len(calls) - 1
        return _harmonic(f0_by_take[k % 3], 3.0, vib_st=3.0)

    out = T._synthesize_beat_chunks(
        thoughts=[("This is a short test sentence for selection.", 0.0)],
        mood="hushed_wonder_tension", sr=SR, gen_take=gen_take, base_temp=0.86, digest="deadbeefcafe",
        clean_text="This is a short test sentence for selection.", raw_tmp=tmp_path / "raw.wav",
        clarity_text="This is a short test sentence for selection.",
    )
    assert len(calls) == 3  # 3 takes for a normal mood
    assert out["passed"] is True
    chosen = out["take_log"][0]
    assert chosen["take"] == 1.0 and abs(chosen["f0_med_hz"] - 148.0) < 6.0


def test_take_count_is_three_and_four_for_hero_moods(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VIDX_TTS_TAKES", raising=False)
    assert T._resolve_takes("hushed_wonder_tension") == 3
    assert T._resolve_takes("open_road_euphoria") == 4
    assert T._resolve_takes("warm_smiling_gratitude") == 4
    monkeypatch.setenv("VIDX_TTS_TAKES", "2")
    assert T._resolve_takes("open_road_euphoria") == 2


def test_prosody_measurement_tracks_pitch_and_span() -> None:
    m = T.measure_prosody(_harmonic(150.0, 2.5, vib_st=0.0), SR)
    assert m["valid"] == 1.0 and abs(m["f0_med_hz"] - 150.0) < 6.0
    wide = T.measure_prosody(_harmonic(150.0, 3.0, vib_st=5.0), SR)
    assert wide["span_st"] > m["span_st"] + 3.0


# ---------------------------------------------------------------------------------------------------------------------
# 3. dramatic turns, breaths, room air
# ---------------------------------------------------------------------------------------------------------------------
def test_em_dash_dramatic_turns_become_breath_pauses() -> None:
    cuts = T.split_into_full_thought_sentences(
        "Carrying her blessing out of Wayanad, we thought the wildest part was behind us — wrong. Next up: Ooty."
    )
    texts = [c[0] for c in cuts]
    assert texts[0].startswith("Carrying her blessing") and texts[0].endswith("behind us...")
    assert texts[1] == "Wrong."
    assert 0.38 <= cuts[0][1] <= 0.48  # breath before the sting

    stuck = T.split_into_full_thought_sentences("Eight hours of riding, nowhere to sleep — completely stuck.")
    assert [c[0] for c in stuck][-1] == "Completely stuck."
    assert 0.38 <= stuck[0][1] <= 0.48 and stuck[-1][1] == 0.0

    love = T.split_into_full_thought_sentences(
        "Even today we still message her — because it was never just food... it was pure love."
    )
    assert love[-1][0] == "Because it was never just food... it was pure love."  # mid-sentence ellipsis stays inside the chunk
    assert 0.38 <= love[0][1] <= 0.48
    assert all("—" not in c[0] for c in love + stuck + cuts)

    # a two-word lead-in is not split off ("Honestly — it ...")
    assert len(T.split_into_full_thought_sentences("Honestly — it was quite a long and tiring day.")) == 1
    # leading ellipsis is dropped and the chunk capitalised
    assert T.split_into_full_thought_sentences("...until a tiny mountain village appeared.")[0][0].startswith("Until")


def test_silence_trim_keeps_natural_inhalation_at_minus_50_dbfs() -> None:
    rng = np.random.default_rng(1)
    breath = rng.normal(0, 1, int(0.30 * SR)).astype(np.float32)
    breath *= (10 ** (-47.0 / 20.0)) / float(np.sqrt(np.mean(breath**2)))  # -47 dBFS inhale (old gate was -44)
    tone = _harmonic(150.0, 0.8, amp=0.25)
    y = np.concatenate([np.zeros(int(0.4 * SR), np.float32), breath, tone, np.zeros(int(0.6 * SR), np.float32)])
    out = T._trim_clause_silence_and_fade(y, SR)
    kept_lead = (out.size / SR) - 0.8 - 0.110  # approx: duration minus tone minus release
    assert kept_lead > 0.30  # inhale + 65 ms attack survives (the -44 dBFS trim kept only ~0.045 s before the tone)
    assert out.size / SR < (0.30 + 0.8 + 0.065 + 0.110 + 0.12)  # but dead silence is still removed
    assert T._TRIM_ATTACK_SEC == 0.065 and T._TRIM_RELEASE_SEC == 0.110 and T._TRIM_THRESHOLD_DBFS == -50.0


def test_room_air_is_low_passed_pink_at_minus_58_dbfs_never_white() -> None:
    n = SR * 4
    air = T._make_room_air(n, SR)
    rms_db = 20 * math.log10(float(np.sqrt(np.mean(air**2))))
    assert rms_db == pytest.approx(-58.0, abs=0.7)
    spec = np.abs(np.fft.rfft(air)) ** 2
    freqs = np.fft.rfftfreq(n, 1 / SR)
    low = spec[(freqs >= 25) & (freqs <= 400)].sum()
    high = spec[freqs > 1000].sum()
    assert high / low < 1e-3  # >30 dB down above 1 kHz: not white
    assert np.allclose(T._make_room_air(1000, SR), T._make_room_air(1000, SR))  # deterministic

    speech = _harmonic(150.0, 1.0)
    with_air = T._apply_room_tone_edges(speech, SR)
    diff = with_air - speech
    mid = diff[int(0.1 * SR) : -int(0.1 * SR)]
    d_spec = np.abs(np.fft.rfft(mid)) ** 2
    d_freqs = np.fft.rfftfreq(mid.size, 1 / SR)
    assert d_spec[d_freqs > 2000].sum() / d_spec.sum() < 1e-3


def test_dead_code_and_scalar_gain_multipliers_are_gone() -> None:
    assert not hasattr(T, "split_into_expressive_breath_clauses")
    src = Path(T.__file__).read_text(encoding="utf-8")
    assert "gain_mult" not in src
    assert "_resolve_sentence_ref" not in src


# ---------------------------------------------------------------------------------------------------------------------
# 4. at most ONE time-stretch, ZERO silent truncation
# ---------------------------------------------------------------------------------------------------------------------
def test_presynth_tempo_only_outside_the_wide_safety_band() -> None:
    for wpm in (112.0, 125.0, 140.0, 166.0):
        assert T._plan_presynth_tempo(wpm) == 1.0
    assert 0.92 <= T._plan_presynth_tempo(175.0) < 1.0
    assert T._plan_presynth_tempo(400.0) == 0.92
    assert 1.0 < T._plan_presynth_tempo(104.0) <= 1.08
    assert T._plan_presynth_tempo(40.0) == 1.08


def test_presynth_tempo_uses_per_mood_band_with_wide_clamp() -> None:
    lo, hi = 126.0, 144.0  # gritty_tired_honesty target -> band (122, 150)
    for wpm in (122.0, 134.0, 148.0, 150.0):
        assert T._plan_presynth_tempo(wpm, lo, hi) == 1.0
    rushed = T._plan_presynth_tempo(166.0, lo, hi)  # field-ref gritty rush must be slowed into the calm cadence
    assert 0.86 <= rushed < 1.0
    assert 166.0 * rushed <= hi + 6.0
    assert T._plan_presynth_tempo(400.0, lo, hi) == 0.86  # clamp
    assert 1.0 < T._plan_presynth_tempo(110.0, lo, hi) <= 1.08
    assert T._plan_presynth_tempo(30.0, lo, hi) == 1.08  # clamp


def test_fit_stretch_is_capped_and_never_stacks_on_a_presynth_stretch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VIDX_STRICT_VO_FIT", "1")
    tempo, spoken = T._plan_fit_tempo(5.0, 5.4, 0.3, pre_stretched=False)
    assert 1.0 < tempo <= 1.05 and spoken == pytest.approx(5.0 / tempo)
    tempo2, spoken2 = T._plan_fit_tempo(5.0, 5.4, 0.3, pre_stretched=True)
    assert tempo2 == 1.0 and spoken2 == 5.0  # stretch already used -> none allowed here
    tempo3, _ = T._plan_fit_tempo(3.0, 6.0, 0.3, pre_stretched=False)
    assert tempo3 == 1.0  # fits comfortably: untouched


def test_vo_overflow_raises_instead_of_truncating(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VIDX_STRICT_VO_FIT", "1")
    monkeypatch.delenv("VIDX_ALLOW_VO_TRUNCATE", raising=False)
    with pytest.raises(ValueError, match=r"VO overflow: 6\.00s speech cannot fit in 5\.00s window without truncation"):
        T._plan_fit_tempo(6.0, 5.0, 0.3, pre_stretched=False)
    # boundary: raw/1.05 + lead == window + 0.08 is still allowed
    window = 5.0 / 1.05 + 0.3 - 0.08
    T._plan_fit_tempo(5.0, window + 1e-3, 0.3, pre_stretched=False)
    # explicit legacy opt-in
    monkeypatch.setenv("VIDX_ALLOW_VO_TRUNCATE", "1")
    T._plan_fit_tempo(6.0, 5.0, 0.3, pre_stretched=False)


def test_pytest_dummy_windows_stay_compatible_without_strict_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VIDX_STRICT_VO_FIT", raising=False)
    monkeypatch.delenv("VIDX_ALLOW_VO_TRUNCATE", raising=False)
    T._plan_fit_tempo(6.0, 2.0, 0.3, pre_stretched=False)  # no raise under PYTEST_CURRENT_TEST


def _fake_presynth(tmp_path: Path, dur: float, meta: dict | None = None):
    wav = _write(tmp_path / "vo_fake.wav", _harmonic(150.0, dur, amp=0.3))
    if meta is not None:
        T._meta_path(wav).write_text(json.dumps(meta))

    def _fake(*_a, **_k):
        return wav, dur, "fake_engine:test"

    return _fake


def _spy_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    seen: list[list[str]] = []
    real = subprocess.run

    def spy(cmd, *a, **k):
        if isinstance(cmd, list) and cmd and cmd[0] == "ffmpeg":
            seen.append(list(cmd))
        return real(cmd, *a, **k)

    monkeypatch.setattr(T.subprocess, "run", spy)
    return seen


def test_synthesize_never_truncates_with_dash_t_and_fits_within_five_percent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("VIDX_STRICT_VO_FIT", "1")
    monkeypatch.setattr(T, "pre_synthesize_calm_narration", _fake_presynth(tmp_path, 5.0, {"presynth_atempo": 1.0}))
    seen = _spy_ffmpeg(monkeypatch)
    out = tmp_path / "out.wav"
    ok, spoken, eng = T.synthesize_storyteller_narration("hello there world", out, 5.30, lead_in_sec=0.30, cache_dir=tmp_path)
    assert ok and eng == "fake_engine:test"
    assert 4.7 < spoken < 5.0  # mild <=1.05x fit stretch
    assert seen and "-t" not in seen[-1] and "atempo=" in seen[-1][seen[-1].index("-af") + 1]
    sr, pcm = wavfile.read(str(out))
    assert pcm.shape[0] / sr >= 5.25  # whole window delivered, speech intact


def test_synthesize_skips_fit_stretch_when_presynth_already_stretched(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("VIDX_STRICT_VO_FIT", "1")
    monkeypatch.setattr(T, "pre_synthesize_calm_narration", _fake_presynth(tmp_path, 5.0, {"presynth_atempo": 0.948}))
    seen = _spy_ffmpeg(monkeypatch)
    ok, spoken, _ = T.synthesize_storyteller_narration("hello there world", tmp_path / "o.wav", 5.4, lead_in_sec=0.30, cache_dir=tmp_path)
    assert ok and spoken == pytest.approx(5.0, abs=1e-3)
    assert "atempo" not in seen[-1][seen[-1].index("-af") + 1]


def test_synthesize_raises_value_error_when_speech_cannot_fit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("VIDX_STRICT_VO_FIT", "1")
    monkeypatch.delenv("VIDX_ALLOW_VO_TRUNCATE", raising=False)
    monkeypatch.setattr(T, "pre_synthesize_calm_narration", _fake_presynth(tmp_path, 6.0, {}))
    with pytest.raises(ValueError, match="VO overflow"):
        T.synthesize_storyteller_narration("a b c", tmp_path / "o.wav", 5.0, lead_in_sec=0.30, cache_dir=tmp_path)
    assert not (tmp_path / "o.wav").exists()


# ---------------------------------------------------------------------------------------------------------------------
# 5. fail-closed clarity gate
# ---------------------------------------------------------------------------------------------------------------------
def _fake_whisper(monkeypatch: pytest.MonkeyPatch, text: str | Exception) -> None:
    def transcribe(*_a, **_k):
        if isinstance(text, Exception):
            raise text
        return {"text": text}

    monkeypatch.setitem(sys.modules, "mlx_whisper", types.SimpleNamespace(transcribe=transcribe))


def test_clarity_gate_fails_closed_on_any_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    wav = _write(tmp_path / "x.wav", _harmonic(150.0, 1.0))
    _fake_whisper(monkeypatch, RuntimeError("model missing"))
    assert T._verify_english_tts_clarity(wav, "The road ended at a lone forest temple.") is False
    monkeypatch.setitem(sys.modules, "mlx_whisper", None)  # ImportError path
    assert T._verify_english_tts_clarity(wav, "The road ended at a lone forest temple.") is False


def test_clarity_gate_requires_68_percent_content_word_match(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    wav = _write(tmp_path / "x.wav", _harmonic(150.0, 1.0))
    expected = "Valley lights glittered across the whole horizon below like stars surrounding our tent"
    _fake_whisper(monkeypatch, expected.lower())
    assert T._verify_english_tts_clarity(wav, expected) is True
    _fake_whisper(monkeypatch, "valley lights glittered across the whole horizon")  # 6 of 11 content words ~ 0.55
    assert T._verify_english_tts_clarity(wav, expected) is False
    assert T._CLARITY_MIN_MATCH == 0.68


# ---------------------------------------------------------------------------------------------------------------------
# 6. sidecar provenance
# ---------------------------------------------------------------------------------------------------------------------
def test_sidecar_meta_records_what_was_actually_used_and_cache_hits_replay_it(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    wav, dur, eng = T.pre_synthesize_calm_narration(
        "The road ended at a lone forest temple.", tmp_path, scene_emotion="hushed_awe"
    )
    if wav is None:
        pytest.skip("no macOS `say` voice available for the CI fallback")
    meta_p = wav.with_suffix(".meta.json")
    assert meta_p.exists()
    meta = json.loads(meta_p.read_text())
    for key in ("engine", "qlora_loaded", "qlora_alpha", "ref_wav", "f0_med_hz", "span_st", "wpm"):
        assert key in meta
    assert meta["engine"] == eng and "qwen3" not in eng  # neural TTS is disabled under pytest: the label must say so
    assert meta["qlora_loaded"] is False and meta["qlora_alpha"] == 0.0
    assert meta["mood"] == "hushed_wonder_tension" and meta["wpm"] and meta["wpm"] > 0

    # a cache hit replays the sidecar verbatim (it never invents a QLoRA label)
    meta["engine"] = "replayed_engine_label"
    meta_p.write_text(json.dumps(meta))
    wav2, _, eng2 = T.pre_synthesize_calm_narration("The road ended at a lone forest temple.", tmp_path, scene_emotion="hushed_awe")
    assert wav2 == wav and eng2 == "replayed_engine_label"

    # a different (authoritative) scene_emotion is a different beat -> different cache entry
    wav3, _, _ = T.pre_synthesize_calm_narration("The road ended at a lone forest temple.", tmp_path, scene_emotion="gritty_tired_honesty")
    assert wav3 != wav


def test_cache_hit_without_sidecar_is_not_labelled_as_qlora(tmp_path: Path) -> None:
    wav, _, _ = T.pre_synthesize_calm_narration("A short line for provenance.", tmp_path, scene_emotion="dawn_anticipation")
    if wav is None:
        pytest.skip("no macOS `say` voice available for the CI fallback")
    wav.with_suffix(".meta.json").unlink()
    _, _, eng = T.pre_synthesize_calm_narration("A short line for provenance.", tmp_path, scene_emotion="dawn_anticipation")
    assert "qlora" not in eng.lower() and "unknown" in eng


# ---------------------------------------------------------------------------------------------------------------------
# 7. references, adapter alpha and field manifest
# ---------------------------------------------------------------------------------------------------------------------
def test_resolve_voice_plan_env_overrides_and_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VIDX_VOICE_REF_SET", raising=False)
    monkeypatch.delenv("VIDX_VISHNU_QLORA_ALPHA", raising=False)
    ref_set, alpha = T._resolve_voice_plan("hushed_wonder_tension")
    assert ref_set in {T.REF_SET_YOUTUBE, T.REF_SET_FIELD} and alpha >= 0.0
    monkeypatch.setenv("VIDX_VOICE_REF_SET", "field_v083")
    monkeypatch.setenv("VIDX_VISHNU_QLORA_ALPHA", "8")
    assert T._resolve_voice_plan("hushed_wonder_tension") == (T.REF_SET_FIELD, 8.0)
    monkeypatch.setenv("VIDX_VISHNU_QLORA_ALPHA", "0")
    assert T._resolve_voice_plan("open_road_euphoria")[1] == 0.0
    assert set(T._V083_MOOD_PROFILE) == set(T._CANONICAL_MOODS)


# The YouTube-trained and field-recorded creator references are personal voice data kept out of git (only their
# manifests are tracked; see docs/HANDOFF.md section 12). On a fresh clone these tests skip instead of failing.
_YOUTUBE_REFS_READY = all(T._resolve_mood_reference(m, T.REF_SET_YOUTUBE) is not None for m in T._CANONICAL_MOODS)
_FIELD_REFS_READY = bool(T._load_field_manifest())
_LOCAL_VOICE_REFS = "creator voice reference WAVs are local-only (not in git); see docs/HANDOFF.md section 12"


@pytest.mark.skipif(not _YOUTUBE_REFS_READY, reason=_LOCAL_VOICE_REFS)
def test_one_reference_per_beat_resolves_to_a_single_existing_wav() -> None:
    for mood in T._CANONICAL_MOODS:
        ref = T._resolve_mood_reference(mood, T.REF_SET_YOUTUBE)
        assert ref is not None and Path(ref["wav"]).exists() and ref["ref_text"]
        assert ref["ref_set"] == T.REF_SET_YOUTUBE
    assert T._resolve_mood_reference("calm_reflective", T.REF_SET_YOUTUBE)["wav"] == T._resolve_mood_reference(
        "midnight_campfire_intimacy", T.REF_SET_YOUTUBE
    )["wav"]


def test_field_manifest_loader_ignores_incomplete_entries(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _write(tmp_path / "ok.wav", _harmonic(150.0, 1.0))
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "references": {
                    "hushed_wonder_tension": {"wav": "ok.wav", "ref_text": "A clean verbatim line."},
                    "gritty_tired_honesty": {"wav": "missing.wav", "ref_text": "File is not there."},
                    "dawn_anticipation": {"wav": "ok.wav", "ref_text": ""},
                    "bogus_mood": {"wav": "ok.wav", "ref_text": "x y z"},
                }
            }
        )
    )
    monkeypatch.setattr(T, "_CREATOR_FIELD_V083_DIR", tmp_path)
    assert set(T._load_field_manifest()) == {"hushed_wonder_tension"}
    ref = T._resolve_mood_reference("hushed_wonder_tension", T.REF_SET_FIELD)
    assert ref["ref_set"] == T.REF_SET_FIELD and ref["wav"] == tmp_path / "ok.wav"
    # a mood without a verified field ref falls back to YouTube truthfully (the sidecar will say youtube)
    if _YOUTUBE_REFS_READY:  # the fallback target is a local-only WAV
        assert T._resolve_mood_reference("gritty_tired_honesty", T.REF_SET_FIELD)["ref_set"] == T.REF_SET_YOUTUBE


def test_shipped_field_manifest_only_contains_gate_passing_clips() -> None:
    mf = T._CREATOR_FIELD_V083_DIR / "manifest.json"
    if not mf.exists():
        pytest.skip("field manifest not generated")
    data = json.loads(mf.read_text())
    if not all((T._CREATOR_FIELD_V083_DIR / ref["wav"]).exists() for ref in data["references"].values()):
        pytest.skip(_LOCAL_VOICE_REFS)
    gates = data["gates"]
    for mood, ref in data["references"].items():
        assert mood in T._CANONICAL_MOODS
        assert (T._CREATOR_FIELD_V083_DIR / ref["wav"]).exists()
        assert ref["snr_db"] >= gates["snr_db_min"] >= 20.0
        assert len(ref["ref_text"].split()) >= gates["min_words"]
        assert ref["asr_agreement_wer"] <= gates["turbo_vs_small_wer_max"]
        assert ref["speaker_cos_xvec_vs_field_anchor"] >= gates["xvec_vs_field_anchor_min"]
        assert ref["speaker_min_window_xvec"] >= gates["xvec_min_window_cosine"]


@pytest.mark.skipif(not _FIELD_REFS_READY, reason=_LOCAL_VOICE_REFS)
def test_wired_profile_only_uses_field_refs_that_exist() -> None:
    field = T._load_field_manifest()
    for mood, prof in T._V083_MOOD_PROFILE.items():
        assert prof["ref_set"] in {T.REF_SET_YOUTUBE, T.REF_SET_FIELD} and 0.0 <= prof["alpha"] <= 32.0
        if prof["ref_set"] == T.REF_SET_FIELD:
            assert mood in field, f"{mood} is wired to a field reference that was never verified"
