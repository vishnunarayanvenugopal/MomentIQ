import pytest

import assemble_explainer as A


def lint(plan, frozen):
    slots, _ = A.build_timeline(plan, A.frozen_vo_rows(plan))     # slots must reference the (mutated) plan's scenes
    return A.lint_plan(plan, slots)


def scene(plan, sid):
    return next(s for s in plan["scenes"] if s["id"] == sid)


def test_shipped_plan_passes(plan, frozen):
    errors, warns = lint(plan, frozen)
    assert errors == [] and warns == []
    assert sum(len(s["inserts"]) for s in plan["scenes"]) == 27


def test_act_a_minimum(mutable_plan, frozen):
    scene(mutable_plan, "scene_06")["inserts"][0]["from"] = 0.05
    errors, _ = lint(mutable_plan, frozen)
    assert any("scene_06" in e and "Act A" in e for e in errors)


def test_same_slot_inserts_must_not_overlap(mutable_plan, frozen):
    scene(mutable_plan, "scene_03")["inserts"][1]["from"] = 0.40       # D01 now starts inside R03a (0.16-0.50)
    errors, _ = lint(mutable_plan, frozen)
    assert any("overlap in the stage slot" in e for e in errors)


def test_stat_and_stage_never_coincide(mutable_plan, frozen):
    scene(mutable_plan, "scene_01")["stat"].pop("until")                # the counter now stays up under D00
    errors, _ = lint(mutable_plan, frozen)
    assert any("stat" in e and "stage:D00_pipeline_overview" in e for e in errors)


def test_callout_column_bottom(mutable_plan, frozen):
    scene(mutable_plan, "scene_02").pop("callout_style")                # four full-size callouts no longer fit
    mutable_plan["layout"]["callouts"]["max_visible"] = 4
    errors, _ = lint(mutable_plan, frozen)
    assert any("callout column ends" in e for e in errors)


def test_callouts_never_enter_presenter_circle(mutable_plan, frozen):
    scene(mutable_plan, "scene_01")["callouts"][0]["at"] = 0.03        # first card while the hero circle is still big
    errors, _ = lint(mutable_plan, frozen)
    assert any("scene_01" in e and "presenter circle" in e for e in errors)


def test_headline_must_clear_stage(mutable_plan, frozen):
    scene(mutable_plan, "scene_02")["headline"] = "353 files of fisheye circles, and a nearly full laptop."
    errors, _ = lint(mutable_plan, frozen)
    assert any("headline" in e and "stage" in e for e in errors)


def test_layout_callouts_stay_clear_of_dock(plan):
    assert plan["layout"]["callouts"]["max_bottom"] < plan["presenter"]["dock"]["cy"] - plan["presenter"]["dock"]["d"] / 2


def test_brand_lint_blocks_vidx_but_allows_paths(mutable_plan, frozen):
    assert A.brand_problems([("a", "VidX turned footage into film")])
    assert A.brand_problems([("a", "Powered by vidx")])
    assert not A.brand_problems([("a", "src/vidx/m05_audio/audio.py")])
    assert not A.brand_problems([("a", "MomentIQ")])
    scene(mutable_plan, "scene_10")["subline"] = "VidX is waiting for a director."
    errors, _ = lint(mutable_plan, frozen)
    assert any("VidX" in e for e in errors)


def test_every_drawn_string_is_branded_momentiq(plan):
    assert A.brand_problems(A.drawn_strings(plan)) == []
    assert any(t == "MomentIQ" for _, t in A.drawn_strings(plan))


def test_veo_tiers_cover_every_scene(plan):
    assert sorted(sum((plan["veo"]["tiers"][t] for t in A.TIERS), [])) == sorted(s["id"] for s in plan["scenes"])
    assert all(scene(plan, s)["veo"]["extend"] == "ambient" for s in [f"scene_0{i}" for i in range(1, 8)])
    assert all(scene(plan, s)["veo"]["extend"] == "hold" for s in ["scene_08", "scene_09", "scene_10"])
    for sc in plan["scenes"]:
        assert "lower-right corner" in plan["veo"]["composition"]
        assert ("five seconds" in sc["veo"]["prompt"]) or ("first four seconds" in sc["veo"]["prompt"])


def test_load_plan_rejects_v1_schema(tmp_path):
    p = tmp_path / "plan.yaml"
    p.write_text((A.ARCHIVE_V1 / "explainer_plan.yaml").read_text())
    with pytest.raises(A.BuildError):
        A.load_plan(p)
