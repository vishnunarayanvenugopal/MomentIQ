from pathlib import Path

import pytest

from vidx.m05_audio.music_vault import (
    DEFAULT_VAULT_DIR,
    build_real_multi_movement_score,
    index_music_vault,
    select_track_for_mood,
    snap_to_nearest_downbeat,
)

# The music tracks are licensed third-party audio and are not in git (see docs/HANDOFF.md section 12).
# On a fresh clone the vault holds only LICENSES.json, so the indexing test cannot run.
_VAULT_AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".opus", ".oga", ".ogg", ".flac"}
_VAULT_HAS_AUDIO = DEFAULT_VAULT_DIR.is_dir() and any(p.suffix.lower() in _VAULT_AUDIO_EXTS for p in DEFAULT_VAULT_DIR.iterdir())


@pytest.mark.skipif(not _VAULT_HAS_AUDIO, reason="assets/music_vault audio is local-only (not in git); see docs/HANDOFF.md section 12")
def test_music_vault_indexing_and_downbeat_snap() -> None:
    cat = index_music_vault()
    assert len(cat.tracks) >= 5
    for tr in cat.tracks:
        assert tr.duration_sec > 60.0
        assert 65.0 <= tr.bpm <= 160.0
        assert len(tr.downbeats_sec) >= 10

    starry = select_track_for_mood("starry_night_wonder", cat)
    assert starry is not None
    folk = select_track_for_mood("sunrise_warm_acoustic", cat, exclude_ids={starry.track_id})
    assert folk is not None
    assert folk.track_id != starry.track_id

    snapped = snap_to_nearest_downbeat(10.12, [4.0, 7.0, 10.0, 13.0], max_shift_sec=0.25)
    assert snapped == 10.0


def test_multi_movement_real_score_builder(tmp_path: Path) -> None:
    out_wav = tmp_path / "four_movement_score.wav"
    res_path, manifest = build_real_multi_movement_score(
        out_wav,
        [
            ("highway_ride_pulse", 12.0),
            ("forest_reality_tension", 10.0),
            ("starry_night_wonder", 12.0),
            ("sunrise_warm_acoustic", 12.0),
        ],
        crossfade_sec=1.5,
    )
    assert res_path.exists()
    assert res_path.stat().st_size > 100_000
    assert len(manifest) == 4
    track_ids = [m["track_id"] for m in manifest]
    # All 4 movements should pick distinct real studio tracks!
    assert len(set(track_ids)) == 4
