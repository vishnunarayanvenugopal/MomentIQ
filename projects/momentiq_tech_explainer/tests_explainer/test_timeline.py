import assemble_explainer as A


def test_frozen_table_reproduces_section_4_2(frozen):
    slots, total = frozen
    assert total == A.FROZEN_TOTAL_SEC == 186.9332
    assert round(total * 30) == A.FROZEN_FRAMES == 5608
    for s in slots:
        sid, start, dur, lead, voice, _tail, vstart, vend, _sha = A.FROZEN_BY_ID[s.scene["id"]]
        assert abs(s.start - start) < 1 / 30
        assert abs(s.dur - dur) < 1 / 30
        assert abs(s.vo_start - vstart) < 1 / 30
        assert abs(s.vo_start + s.vo["dur"] - vend) < 0.002
    assert A.timeline_guard(slots, total) == []


def test_guard_flags_drift_over_one_frame(plan):
    rows = A.frozen_vo_rows(plan)
    rows[3] = {**rows[3], "dur": rows[3]["dur"] + 0.2}            # a re-synthesised scene 04 that is 0.2 s longer
    slots, total = A.build_timeline(plan, rows)
    msgs = A.timeline_guard(slots, total)
    assert any("scene_04" in m for m in msgs) and any("total" in m for m in msgs)


def test_guard_tolerates_sub_frame_noise(plan):
    rows = [{**r, "dur": r["dur"] + 0.004} for r in A.frozen_vo_rows(plan)]
    slots, total = A.build_timeline(plan, rows)
    assert not any("scene_01" in m for m in A.timeline_guard(slots, total))


def test_narration_files_match_frozen_hashes(plan):
    for sc in plan["scenes"]:
        wav = A.NARRATION_DIR / f"{sc['id']}.wav"
        if wav.exists():
            assert A.file_sha256(wav).startswith(A.FROZEN_BY_ID[sc["id"]][8])


def test_v1_frozen_fields_untouched(plan):
    import yaml
    v1 = yaml.safe_load((A.ARCHIVE_V1 / "explainer_plan.yaml").read_text())
    assert v1["render"] == plan["render"]
    for a, b in zip(v1["scenes"], plan["scenes"]):
        for k in ("narration", "tts_text", "mood", "lead_in_sec", "tail_sec"):
            assert a.get(k) == b.get(k), (a["id"], k)
