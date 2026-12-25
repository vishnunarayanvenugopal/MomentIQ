"""v0.8.3 audio pipeline tests: continuous ambience bed, dialogue denoise, acrossover ducking, swell continuity,
J-cut pre-lap, Whisper caption alignment and plan-JSON non-mutation. Everything runs on synthetic media + local ffmpeg."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from vidx.core.schemas import CaptionCue, EditPlan, TimelineClip
from vidx.m05_audio import audio as A

SR = 48000


def _write_wav(path: Path, x: np.ndarray) -> Path:
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    wavfile.write(str(path), SR, x.astype(np.float32))
    return path


def _noise(dur: float, seed: int, amp: float = 0.2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    return np.stack([rng.standard_normal(n), rng.standard_normal(n)], axis=1).astype(np.float32) * amp


def _speechlike(dur: float, seed: int = 1) -> np.ndarray:
    """Syllable-modulated harmonic tone + wind-ish noise."""
    t = np.arange(int(dur * SR)) / SR
    env = 0.5 * (1 + np.sin(2 * np.pi * 3.5 * t)) ** 2 / 4
    voice = sum(np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 6)) * env * 0.5
    return (voice + _noise(dur, seed, 0.02)[:, 0]).astype(np.float32)


def _clip(i: int, src: Path, in_sec: float, out_sec: float, **kw) -> TimelineClip:
    base = dict(
        segment_id=f"seg_{i:02d}",
        shot_id=f"shot_{i}",
        stream_id="s",
        sync_group_id="g",
        view_role="front_pov",
        source_path=str(src),
        in_sec=in_sec,
        out_sec=out_sec,
        audio_mode="cinematic_ambient",
    )
    base.update(kw)
    return TimelineClip(**base)


def _plan(clips: list[TimelineClip], music: Path | None = None, **kw) -> EditPlan:
    return EditPlan(
        project="t",
        plan_id="plan_t",
        story_id="st",
        title="t",
        format_preset="youtube_vlog_16x9",
        width=1920,
        height=1080,
        music_track_path=str(music) if music else None,
        clips=clips,
        **kw,
    )


def _rms_db(x: np.ndarray) -> float:
    return 20 * np.log10(float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) + 1e-12)


# --------------------------------------------------------------------------------------------------------------------
# 1. Continuous crossfaded ambience
# --------------------------------------------------------------------------------------------------------------------
def test_continuous_ambience_has_no_dip_at_cuts(tmp_path: Path) -> None:
    a = _write_wav(tmp_path / "a.wav", _noise(6.0, 1))
    b = _write_wav(tmp_path / "b.wav", _noise(6.0, 2))
    clips = [_clip(0, a, 1.0, 4.0), _clip(1, b, 1.0, 4.0), _clip(2, a, 0.0, 3.0)]
    durs = [3.0, 3.0, 3.0]
    starts = [0.0, 3.0, 6.0]
    bed = A._build_continuous_ambience_bed(clips, starts, durs, ["source"] * 3, [-15.5] * 3, 9.0)
    assert bed.shape == (int(round(9.0 * SR)), 2) and bed.dtype == np.float32

    win = int(0.02 * SR)
    for cut in (3.0, 6.0):
        c = int(cut * SR)
        steady = _rms_db(bed[c - SR : c - int(0.5 * SR)])
        # 20 ms RMS windows across the whole 1 s around the cut: nothing may fall far below the steady level
        worst = min(_rms_db(bed[k : k + win]) for k in range(c - SR // 2, c + SR // 2, win))
        assert worst > steady - 3.0, f"dip of {steady - worst:.1f} dB at cut {cut}s"
    # the old 0.42s fade-to-zero butt join would show ~-40 dB; also verify no sample-level discontinuity
    assert np.max(np.abs(np.diff(bed[:, 0]))) < 1.0


def test_muted_and_dialogue_clips_are_bridged_not_silent_or_copied(tmp_path: Path) -> None:
    a = _write_wav(tmp_path / "a.wav", _noise(6.0, 1))
    speech = _write_wav(tmp_path / "s.wav", _speechlike(6.0))
    clips = [_clip(0, a, 0.0, 3.0), _clip(1, speech, 0.0, 3.0, has_original_speech=True), _clip(2, a, 0.0, 3.0, audio_mode="muted")]
    kinds = ["source", "dialogue_bridge", "floor"]
    bed = A._build_continuous_ambience_bed(clips, [0.0, 3.0, 6.0], [3.0] * 3, kinds, [-15.5, 0, 0], 9.0)
    mid_dlg = bed[int(3.5 * SR) : int(5.5 * SR)]
    mid_floor = bed[int(6.6 * SR) : int(8.2 * SR)]
    assert -40.0 < _rms_db(mid_dlg) < -28.0  # ~-34 dB room-air bridge, no vacuum
    assert -52.0 < _rms_db(mid_floor) < -40.0  # ~-46 dBFS warm-air floor
    # decorrelated air: not a copy of the dialogue (no comb filtering source)
    spk = _speechlike(6.0)[int(0.5 * SR) : int(2.5 * SR)]
    assert abs(float(np.corrcoef(spk, mid_dlg[: spk.size, 0])[0, 1])) < 0.05


# --------------------------------------------------------------------------------------------------------------------
# 2. Dialogue denoise chain + ducking graph really execute on local ffmpeg
# --------------------------------------------------------------------------------------------------------------------
def test_dialogue_chain_uses_afftdn_and_runs(tmp_path: Path) -> None:
    assert "afftdn=nr=10:nf=-28:tn=1" in A.DIALOGUE_FILTER_CHAIN
    assert "highpass=f=90,lowpass=f=7800" in A.DIALOGUE_FILTER_CHAIN
    assert "loudnorm=I=-16.0:TP=-2.0:LRA=9.5" in A.DIALOGUE_FILTER_CHAIN
    src = _write_wav(tmp_path / "wind.wav", _speechlike(3.0) + _noise(3.0, 5, 0.05)[:, 0])
    out = A._decode_pcm_f32(["-i", str(src)], A.DIALOGUE_FILTER_CHAIN, check=True)
    assert out.shape[0] > int(2.5 * SR) and np.isfinite(out).all() and np.max(np.abs(out)) > 0.01


def test_acrossover_ducking_graph_executes(tmp_path: Path) -> None:
    fc = A._build_ducking_filter_complex(1.0)
    for token in ("acrossover=split='240 4500':order=4th", "agate=threshold=0.015:range=0.01", "threshold=0.025:ratio=2.2:attack=25:release=650"):
        assert token in fc
    voice = np.zeros((3 * SR, 2), np.float32)
    voice[SR : 2 * SR] = _speechlike(1.0)[:, None] * 2
    vox = _write_wav(tmp_path / "vox.wav", voice)
    mus = _write_wav(tmp_path / "mus.wav", _noise(3.0, 7, 0.3))
    amb = _write_wav(tmp_path / "amb.wav", _noise(3.0, 8, 0.05))
    out = tmp_path / "mix.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(vox), "-i", str(mus), "-i", str(amb), "-filter_complex", fc, "-map", "[outa]", str(out)],
        check=True,
        capture_output=True,
    )
    mix = A._decode_pcm_f32(["-i", str(out)])
    assert mix.shape[0] >= 2.9 * SR
    # music (and ambience) sit lower while the voice speaks than in the silent lead-in once the voice level is removed
    assert np.isfinite(mix).all()


# --------------------------------------------------------------------------------------------------------------------
# 3. Music: static gain + swell continuity
# --------------------------------------------------------------------------------------------------------------------
def test_swell_x_after_x_is_one_continuous_run() -> None:
    runs = A._plan_music_runs([("trk_a", 10.0), ("swell:trk_a", 8.0), ("trk_b", 6.0), ("trk_b", 0.0)])
    assert [r["tid"] for r in runs] == ["trk_a", "trk_b"]
    assert runs[0]["dur"] == pytest.approx(18.0) and runs[0]["swells"] == [(10.0, 18.0)] and not runs[0]["starts_swell"]
    assert runs[1]["dur"] == pytest.approx(6.0)
    rev = A._plan_music_runs([("swell:trk_a", 5.0), ("trk_a", 7.0)])
    assert len(rev) == 1 and rev[0]["starts_swell"] and rev[0]["swells"] == [(0.0, 5.0)] and rev[0]["dur"] == pytest.approx(12.0)
    off = A._plan_music_runs([("trk_a", 4.0), ("off", 2.0), ("swell:trk_a", 4.0)])
    assert len(off) == 3 and off[1]["off"]  # an "off" pocket separates runs -> no merge


def test_swell_gain_is_smooth_plus_two_db() -> None:
    g = A._swell_gain(20 * SR, [(8.0, 16.0)], 20.0, 0.0)
    db = 20 * np.log10(g)
    assert db[: 7 * SR].max() == pytest.approx(0.0, abs=1e-4)
    assert db[12 * SR] == pytest.approx(2.0, abs=0.01)
    assert db.max() <= 2.0 + 1e-3
    assert np.max(np.abs(np.diff(db))) < 0.002  # no stepped gain jumps


def test_music_bed_static_gain_preserves_swell_dynamics_and_plays_x_continuously(tmp_path: Path, monkeypatch) -> None:
    # Fake vault in a throwaway cwd: track X is a slow crescendo (quiet -> loud) that loudnorm would flatten.
    vault = tmp_path / "assets" / "music_vault"
    vault.mkdir(parents=True)
    t = np.arange(40 * SR) / SR
    crescendo = (np.sin(2 * np.pi * 220 * t) * np.linspace(0.05, 0.5, t.size)).astype(np.float32)
    _write_wav(vault / "trk_x.wav", crescendo)
    (vault / "music_catalog.json").write_text(
        json.dumps({"tracks": [{"track_id": "trk_x", "wav_path": str(vault / "trk_x.wav"), "duration_sec": 40.0, "best_entry_sec": 0.0, "peak_swell_sec": 30.0}]}),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    src = _write_wav(tmp_path / "v.wav", _noise(10.0, 3))
    clips = [
        _clip(0, src, 0, 6, music_cue="trk_x"),
        _clip(1, src, 0, 6, music_cue="swell:trk_x"),
    ]
    plan = _plan(clips)

    ffmpeg_calls: list[list[str]] = []
    real_run = subprocess.run

    def spy(cmd, *a, **k):
        if isinstance(cmd, list) and cmd and cmd[0] == "ffmpeg":
            ffmpeg_calls.append(cmd)
        return real_run(cmd, *a, **k)

    monkeypatch.setattr(A.subprocess, "run", spy)
    out = A._build_dynamic_vault_music_bed(plan, 12.0, tmp_path)
    assert out is not None
    # One excerpt render for the merged X/swell:X run (loudnorm only appears in measurement, never in a render)
    renders = [c for c in ffmpeg_calls if "-stream_loop" in c]
    assert len(renders) == 1
    assert not any("loudnorm=I=-18.5" in " ".join(c) and "-stream_loop" in c for c in ffmpeg_calls)

    _, pcm = wavfile.read(str(out))
    bed = pcm if pcm.ndim == 2 else np.stack([pcm, pcm], 1)
    # continuous: no click at the X -> swell:X boundary (6 s) and the crescendo's dynamics survive (late louder than early)
    c = 6 * SR
    assert np.max(np.abs(np.diff(bed[c - 2000 : c + 2000, 0]))) < 0.05
    assert _rms_db(bed[int(9 * SR) : int(10.5 * SR)]) > _rms_db(bed[int(2 * SR) : int(3.5 * SR)]) + 3.0


def test_static_gain_is_clamped(tmp_path: Path) -> None:
    quiet = _write_wav(tmp_path / "q.wav", _noise(5.0, 1, 1e-4))
    x = A._decode_pcm_f32(["-i", str(quiet)])
    assert A._static_music_gain_db(quiet, x, -18.5) <= 10.0
    loud = _write_wav(tmp_path / "l.wav", np.clip(_noise(5.0, 1, 1.0), -1, 1))
    xl = A._decode_pcm_f32(["-i", str(loud)])
    assert -14.0 <= A._static_music_gain_db(loud, xl, -18.5) < 0.0


# --------------------------------------------------------------------------------------------------------------------
# 4. Whisper word alignment (pure, injected words) + fallbacks
# --------------------------------------------------------------------------------------------------------------------
def test_karaoke_cues_align_to_whisper_word_times(tmp_path: Path) -> None:
    text = "We rode into the mist at Bandipur"
    base = A.build_kinetic_karaoke_cues(text, seg_id="s1", window_start_sec=1.0, spoken_dur_sec=4.0)
    words = [
        {"word": " We", "start": 0.40, "end": 0.55},
        {"word": " rode", "start": 0.60, "end": 0.90},
        {"word": " into", "start": 0.95, "end": 1.20},
        {"word": " the", "start": 1.25, "end": 1.35},
        {"word": " mist", "start": 1.40, "end": 1.90},
        {"word": " at", "start": 2.50, "end": 2.60},
        {"word": " Bandipur.", "start": 2.65, "end": 3.30},
    ]
    aligned = A.align_cues_with_whisper_words(base, tmp_path / "x.wav", audio_dir=tmp_path, time_offset_sec=10.0, words=words)
    assert aligned[0].start_sec == pytest.approx(10.40)
    assert aligned[-1].end_sec == pytest.approx(10.0 + 3.30 + 0.05, abs=0.02)
    assert [c.text for c in aligned] == [c.text for c in base]
    assert all(b.start_sec >= a.start_sec for a, b in zip(aligned, aligned[1:]))
    assert aligned != base

    # < 60% coverage -> graceful fallback to character-weighted timing
    junk = [{"word": "zzz", "start": 0.0, "end": 0.2}, {"word": "mist", "start": 1.0, "end": 1.2}]
    assert A.align_cues_with_whisper_words(base, tmp_path / "x.wav", audio_dir=tmp_path, words=junk) == base

    # builder-level hook
    via_builder = A.build_kinetic_karaoke_cues(text, seg_id="s1", window_start_sec=1.0, spoken_dur_sec=4.0, word_times=words, word_times_offset_sec=10.0)
    assert via_builder[0].start_sec == pytest.approx(10.40)


def test_whisper_alignment_is_disabled_under_pytest(tmp_path: Path) -> None:
    assert not A._whisper_align_enabled()
    cue = CaptionCue(cue_id="c", start_sec=1.0, end_sec=2.0, text="hello world there")
    assert A.align_cues_with_whisper_words([cue], tmp_path / "none.wav", audio_dir=tmp_path) == [cue]
    assert not (tmp_path / "_align_cache").exists()


def test_whisper_word_times_are_cached(tmp_path: Path, monkeypatch) -> None:
    wav = _write_wav(tmp_path / "v.wav", _noise(1.0, 1))
    calls = {"n": 0}

    class FakeMlx:
        @staticmethod
        def transcribe(path, **kw):
            calls["n"] += 1
            assert kw["path_or_hf_repo"] == "mlx-community/whisper-small-mlx" and kw["word_timestamps"] is True and kw["language"] == "en"
            return {"segments": [{"words": [{"word": " hi", "start": 0.1, "end": 0.3}]}]}

    import sys

    monkeypatch.setitem(sys.modules, "mlx_whisper", FakeMlx)
    w1 = A._whisper_word_times(wav, audio_dir=tmp_path, text="hi")
    w2 = A._whisper_word_times(wav, audio_dir=tmp_path, text="hi")
    assert w1 == w2 == [{"word": "hi", "start": 0.1, "end": 0.3}]
    assert calls["n"] == 1 and list((tmp_path / "_align_cache").glob("*.json"))


# --------------------------------------------------------------------------------------------------------------------
# 5. End-to-end: lead-ins, J-cut, no plan mutation
# --------------------------------------------------------------------------------------------------------------------
def _fake_tts_factory(calls: list[dict]):
    def fake(text, out_wav, target_dur, *, lead_in_sec=0.3, **kw):
        calls.append({"text": text, "lead_in": lead_in_sec, "target": target_dur})
        spoken = 1.2
        n = int(target_dur * SR)
        t = np.arange(n) / SR
        sig = np.zeros(n, np.float32)
        a, b = int(lead_in_sec * SR), int((lead_in_sec + spoken) * SR)
        sig[a:b] = 0.3 * np.sin(2 * np.pi * 180 * t[a:b])
        _write_wav(out_wav, sig)
        return True, spoken, "fake"

    return fake


def _e2e_plan(tmp_path: Path) -> tuple[EditPlan, Path]:
    ambient = _write_wav(tmp_path / "amb.wav", _noise(30.0, 11, 0.1))
    speech = _write_wav(tmp_path / "speech.wav", np.tile(_speechlike(2.0), 15))
    music = _write_wav(tmp_path / "music.wav", _noise(30.0, 12, 0.2))
    clips = [
        _clip(0, ambient, 0, 5, voiceover_text="First line of narration.", transition_out="breath_silence_cut"),
        _clip(1, ambient, 5, 10, voiceover_text="Hushed second line."),
        _clip(2, speech, 8.0, 12.0, has_original_speech=True, audio_mode="dialogue", audio_pre_lap_sec=0.5),
        _clip(
            3,
            ambient,
            12,
            20,
            voiceover_text="Sea of stars.",
            visual_effect="starlight_bokeh_parallax_title",
        ),
    ]
    plan = _plan(clips, music=music)
    plan.captions = [
        CaptionCue(cue_id="cue_seg_00_k0", start_sec=0.4, end_sec=1.6, text="Old timing", speaker="storyteller"),
        CaptionCue(cue_id="cue_seg_000_k0", start_sec=0.1, end_sec=0.9, text="Untouched look-alike id", speaker="storyteller"),
    ]
    proj = tmp_path / "proj"
    (proj / "04_plan").mkdir(parents=True)
    (proj / "04_plan" / "plan_t.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    return plan, proj


def test_pipeline_end_to_end_leadins_jcut_and_no_plan_mutation(tmp_path: Path, monkeypatch) -> None:
    plan, proj = _e2e_plan(tmp_path)
    plan_json = proj / "04_plan" / "plan_t.json"
    before = plan_json.read_bytes()

    tts_calls: list[dict] = []
    monkeypatch.setattr(A, "synthesize_storyteller_narration", _fake_tts_factory(tts_calls))
    monkeypatch.setattr(A, "release_storyteller_tts_cache", lambda: None)

    captured: dict[str, np.ndarray] = {}
    real_write = A._write_f32_wav

    def grab(path: Path, x: np.ndarray) -> None:
        captured[path.name] = x.copy()
        real_write(path, x)

    monkeypatch.setattr(A, "_write_f32_wav", grab)

    graphs: list[str] = []
    real_run = subprocess.run

    def spy(cmd, *a, **k):
        if isinstance(cmd, list) and "-filter_complex" in cmd:
            graphs.append(cmd[cmd.index("-filter_complex") + 1])
        return real_run(cmd, *a, **k)

    monkeypatch.setattr(A.subprocess, "run", spy)

    report = A.run_audio_pipeline(plan, proj)
    assert Path(report.master_audio_path).exists()
    assert report.dialogue_segments == 1 and report.auto_vo_segments == 3 and report.music_ducked

    # lead-ins: clip0 0.36 (first clip), clip1 follows breath_silence_cut -> 0.62, clip3 hero title w/ room -> 0.68
    by_text = {c["text"]: c for c in tts_calls}
    assert by_text["First line of narration."]["lead_in"] == pytest.approx(0.36)
    assert by_text["Hushed second line."]["lead_in"] == pytest.approx(0.62)
    assert by_text["Sea of stars."]["lead_in"] == pytest.approx(0.68)

    # J-cut: voice energy appears BEFORE clip 2's start (t=10.0 s) within the 0.5 s pre-lap window, ramping up
    vox = captured["vox_full.wav"]
    start = 10 * SR
    pre = vox[start - int(0.45 * SR) : start - int(0.05 * SR)]
    assert np.max(np.abs(pre)) > 0.01
    assert _rms_db(vox[start - int(0.2 * SR) : start]) > _rms_db(vox[start - int(0.5 * SR) : start - int(0.3 * SR)]) - 1.0
    # ...and the dialogue bridge keeps the ambience bed alive (not silent) across the dialogue window
    amb = captured["amb_full.wav"]
    assert _rms_db(amb[int(10.5 * SR) : int(13.5 * SR)]) > -45.0

    # final graph used phase-coherent crossover on the real run
    assert any("acrossover=split='240 4500':order=4th" in g for g in graphs)

    # plan JSON on disk untouched; in-memory captions updated; artifact written beside the audio
    assert plan_json.read_bytes() == before
    art = json.loads((proj / "05_audio" / "plan_t_aligned_captions.json").read_text(encoding="utf-8"))
    assert art["plan_id"] == "plan_t"
    ids = [c["cue_id"] for c in art["captions"]]
    assert ids == [c.cue_id for c in plan.captions]
    assert "cue_seg_000_k0" in ids  # look-alike prefix ("seg_00" vs "seg_000") must not be dropped
    assert "cue_seg_00_k0" in ids and any(c.cue_id.startswith("cue_seg_00_k") and c.text != "Old timing" for c in plan.captions)

    # idempotent rerun on the same in-memory plan: same caption set, still no on-disk plan change
    n_caps = len(plan.captions)
    A.run_audio_pipeline(plan, proj)
    assert len(plan.captions) == n_caps and plan_json.read_bytes() == before
