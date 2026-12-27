"""Pure lint checks on plan.yaml (the source of truth for the Vantage LinkedIn video).

No media is touched. Spec: fable_vantage_linkedin_video_plan.md section 10.6 (T5).
Run from anywhere:
    /Users/vishnunarayanvenugopal/Desktop/VidX/.venv/bin/python -m pytest \
        /Users/vishnunarayanvenugopal/Desktop/VidX/projects/vantage_linkedin_video/tests -q
"""

import re
from pathlib import Path

import pytest
import yaml

PROJECT_DIR = Path(__file__).resolve().parent.parent
PLAN_PATH = PROJECT_DIR / "plan.yaml"

# The only exempt URLs: public Google product pages that plan.yaml itself defines
# (flow.url and vids.url). They are the tool pages the operator opens in a browser, not
# repo links, so the "every http(s) URL is the Vantage repo" rule cannot apply to them.
EXEMPT_URLS = {
    "https://labs.google/fx/tools/flow": ("flow", "url"),
    "https://vids.google.com": ("vids", "url"),
}
REPO_URL_PREFIX = "https://github.com/vishnunarayanvenugopal/Vantage"


@pytest.fixture(scope="module")
def plan_text():
    return PLAN_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def plan(plan_text):
    return yaml.safe_load(plan_text)


def _all_lines(plan):
    return {line["id"]: line for line in plan["lines"]}


def _all_shots(plan):
    for group in plan["groups"]:
        for shot in group["shots"]:
            yield group, shot


def _defined_overlay_ids(plan):
    ov = plan["overlays"]
    ids = [t["id"] for t in ov["titles"]]
    ids += [p["id"] for p in ov["proof_cards"]]
    ids += [step["id"] for step in ov["diagram"]["steps"]]
    ids.append(ov["end_card"]["id"])
    return ids


def _sentence_count(s):
    return len([part for part in re.split(r"[.!?]", s) if part.strip()])


# ---------------------------------------------------------------------------------------------
# 1. Line ids, group coverage and optional trims
# ---------------------------------------------------------------------------------------------

def test_line_ids_unique_and_in_order(plan):
    ids = [line["id"] for line in plan["lines"]]
    assert len(ids) == len(set(ids)), f"duplicate line ids: {ids}"
    assert ids == [f"L{i:02d}" for i in range(1, 30)], f"line ids not L01..L29 in order: {ids}"


def test_every_group_line_exists(plan):
    known = set(_all_lines(plan))
    for group in plan["groups"]:
        for line_id in group["lines"]:
            assert line_id in known, f"group {group['id']} references unknown line {line_id}"


def test_groups_cover_every_line_once_in_order(plan):
    flat = [line_id for group in plan["groups"] for line_id in group["lines"]]
    assert len(flat) == len(set(flat)), f"a line appears in more than one group position: {flat}"
    assert flat == sorted(flat), f"group order does not follow line order: {flat}"

    all_ids = [line["id"] for line in plan["lines"]]
    absent = [line_id for line_id in all_ids if line_id not in flat]
    optional_lines = {line["id"] for line in plan["lines"] if line.get("optional")}
    trim_order = plan["voice"]["trim_order_if_over_165s"]

    for line_id in absent:
        assert line_id in optional_lines, f"{line_id} is absent from groups but not marked optional"
        assert line_id in trim_order, f"{line_id} is absent but missing from voice.trim_order_if_over_165s"
        owning = [g for g in plan["groups"] if line_id in g["lines"]]
        # Its group would be the trimmed one, so it must be optional too.
        assert owning == [] or all(g.get("optional") for g in owning)


def test_trimmed_lines_have_optional_groups(plan):
    # voice.trim_order_if_over_165s drops lines and their groups; each such line must be optional
    # and its group must be marked optional, so a trim never removes a required beat.
    lines = _all_lines(plan)
    for line_id in plan["voice"]["trim_order_if_over_165s"]:
        assert line_id in lines, f"trim_order names unknown line {line_id}"
        assert lines[line_id].get("optional") is True, f"{line_id} is trimmed but not marked optional"
        groups = [g for g in plan["groups"] if line_id in g["lines"]]
        assert groups, f"{line_id} has no group"
        assert all(g.get("optional") for g in groups), f"{line_id} sits in a non-optional group"


# ---------------------------------------------------------------------------------------------
# 2. Overlay references
# ---------------------------------------------------------------------------------------------

def test_every_shot_overlay_is_defined(plan):
    defined = set(_defined_overlay_ids(plan))
    for group, shot in _all_shots(plan):
        overlay = shot.get("overlay")
        if overlay is None:
            continue
        assert overlay["id"] in defined, f"group {group['id']} uses undefined overlay {overlay['id']}"


def test_every_defined_overlay_is_used(plan):
    used = {shot["overlay"]["id"] for _, shot in _all_shots(plan) if shot.get("overlay")}
    for overlay_id in _defined_overlay_ids(plan):
        assert overlay_id in used, f"overlay {overlay_id} is defined but no shot uses it"


def test_diagram_and_end_card_ids_are_the_names_used(plan):
    ov = plan["overlays"]
    assert [s["id"] for s in ov["diagram"]["steps"]] == ["AD01a", "AD01b"]
    assert ov["end_card"]["id"] == "EC01"


# ---------------------------------------------------------------------------------------------
# 3. Flow and Vids scene coverage
# ---------------------------------------------------------------------------------------------

def test_flow_scenes_1_to_20_all_used(plan):
    scene_ids = {scene["id"] for scene in plan["flow"]["scenes"]}
    assert scene_ids == set(range(1, 21)), f"flow scenes defined: {sorted(scene_ids)}"

    used = set()
    for _, shot in _all_shots(plan):
        match = re.fullmatch(r"flow:(\d+)", shot["src"])
        if match:
            used.add(int(match.group(1)))
    missing = sorted(set(range(1, 21)) - used)
    assert not missing, f"flow scenes never used by a shot: {missing}"


def test_vids_scenes_v1_to_v5_used(plan):
    scene_ids = [scene["id"] for scene in plan["vids"]["scenes"]]
    assert scene_ids == ["V1", "V2", "V3", "V4", "V5"]

    used = set()
    groups_using = {}
    for group, shot in _all_shots(plan):
        match = re.fullmatch(r"vids:(V\d)", shot["src"])
        if match:
            used.add(match.group(1))
            groups_using.setdefault(match.group(1), []).append(group)

    missing = [scene for scene in scene_ids if scene not in used]
    # V4 may be absent only when its only group (g17) is trimmed (optional).
    for scene in missing:
        assert scene == "V4", f"vids scene {scene} is never used"
        assert all(g.get("optional") for g in groups_using.get("V4", [])) or not groups_using.get("V4")
    assert not missing, f"vids scenes never used: {missing}"


# ---------------------------------------------------------------------------------------------
# 4. Shot overlay cardinality
# ---------------------------------------------------------------------------------------------

def test_no_shot_has_more_than_one_overlay(plan):
    for group, shot in _all_shots(plan):
        overlay_keys = [k for k in shot if "overlay" in k]
        assert len(overlay_keys) <= 1, f"group {group['id']} shot has keys {overlay_keys}"
        if "overlay" in shot:
            assert isinstance(shot["overlay"], dict), f"group {group['id']} overlay is not a single entry"


def test_no_vids_shot_has_an_overlay(plan):
    for group, shot in _all_shots(plan):
        if shot["src"].startswith("vids:"):
            assert "overlay" not in shot, f"vids shot in group {group['id']} has an overlay"


# ---------------------------------------------------------------------------------------------
# 5. Banned strings in on-screen text
# ---------------------------------------------------------------------------------------------

def _on_screen_strings(plan):
    """Yield (owner_id, text) for every string that is rendered on screen."""
    for line in plan["lines"]:
        yield line["id"], line["text"]
    for title in plan["overlays"]["titles"]:
        for key in ("text", "sub", "kicker"):
            if title.get(key):
                yield title["id"], title[key]
    for card in plan["overlays"]["proof_cards"]:
        yield card["id"], card["path_chip"]
        for shown in card["show"]:
            yield card["id"], shown
        if card.get("caption"):
            yield card["id"], card["caption"]
    for step in plan["overlays"]["diagram"]["steps"]:
        for node in step.get("nodes", []):
            for item in node["items"]:
                yield step["id"], item
        for add in step.get("adds", []):
            for item in add["items"]:
                yield step["id"], item
        if step.get("footnote"):
            yield step["id"], step["footnote"]
    for element in plan["overlays"]["end_card"]["elements"]:
        yield plan["overlays"]["end_card"]["id"], element
    header = plan["overlays"]["feed_4x5_layout"]["header"]
    yield "feed_4x5_header", header["title"]
    yield "feed_4x5_header", header["sub"]
    yield "feed_4x5_footer", plan["overlays"]["feed_4x5_layout"]["footer"]["text"]
    for scene in plan["vids"]["scenes"]:
        for item in scene["copy"]:
            yield scene["id"], item["text"]


def test_no_banned_string_on_screen(plan):
    banned = plan["qa"]["banned_strings"]
    exempt = plan["qa"]["banned_strings_exempt"]  # {banned_string: [owner ids allowed]}
    failures = []
    for owner, text in _on_screen_strings(plan):
        lowered = text.lower()
        for bad in banned:
            if bad.lower() in lowered and owner not in exempt.get(bad, []):
                failures.append(f"{owner}: {bad!r} in {text!r}")
    assert not failures, "banned strings on screen:\n" + "\n".join(failures)


def test_banned_exemption_is_only_the_listed_one(plan):
    # Guard against the exemption list silently growing.
    assert plan["qa"]["banned_strings_exempt"] == {"lego": ["PC03"]}


# ---------------------------------------------------------------------------------------------
# 6. Secret patterns over the whole file
# ---------------------------------------------------------------------------------------------

def test_secret_patterns_none_in_file(plan_text, plan):
    # The two Google tool URLs are public product pages defined by the plan (flow.url, vids.url).
    # Remove only those exact literals before scanning; every other pattern still applies to them.
    assert plan["flow"]["url"] == "https://labs.google/fx/tools/flow"
    assert plan["vids"]["url"] == "https://vids.google.com"
    scan_text = plan_text
    for exempt_url in EXEMPT_URLS:
        assert scan_text.count(exempt_url) == 1, f"exempt URL {exempt_url} must appear exactly once"
        scan_text = scan_text.replace(exempt_url, "")

    hits = []
    for pattern in plan["qa"]["secret_patterns"]:
        for match in re.finditer(pattern, scan_text):
            hits.append((pattern, match.group(0)))
    assert not hits, f"secret pattern hits: {hits}"


def test_every_other_url_is_the_vantage_repo(plan_text):
    urls = re.findall(r"https?://\S+", plan_text)
    for url in urls:
        cleaned = url.rstrip("\"',")
        if cleaned in EXEMPT_URLS:
            continue
        assert cleaned.startswith(REPO_URL_PREFIX), f"non-repo URL in plan.yaml: {cleaned}"


# ---------------------------------------------------------------------------------------------
# 7. Flow prompts: style lock, negative, no element shorthand
# ---------------------------------------------------------------------------------------------

def test_flow_prompts_have_style_lock_and_negative(plan):
    flow = plan["flow"]
    style, negative = flow["style_lock"], flow["negative"]
    for scene in flow["scenes"]:
        joined = style + " " + scene["body"] + " " + negative
        assert style in joined, f"scene {scene['id']} prompt lacks the style lock"
        assert negative in joined, f"scene {scene['id']} prompt lacks the negative"


def test_flow_prompts_have_no_element_shorthand_names(plan):
    flow = plan["flow"]
    names = list(flow["elements"].keys())
    for scene in flow["scenes"]:
        joined = flow["style_lock"] + " " + scene["body"] + " " + flow["negative"]
        for name in names:
            assert not re.search(rf"\b{re.escape(name)}\b", joined), (
                f"scene {scene['id']} prompt contains shorthand {name!r}"
            )


# ---------------------------------------------------------------------------------------------
# 8. Sentence parity between text and say
# ---------------------------------------------------------------------------------------------

def test_text_and_say_have_same_sentence_count(plan):
    for line in plan["lines"]:
        if "say" not in line:
            continue
        text_n = _sentence_count(line["text"])
        say_n = _sentence_count(line["say"])
        assert text_n == say_n, (
            f"{line['id']}: text has {text_n} sentences, say has {say_n}"
        )


# ---------------------------------------------------------------------------------------------
# 9. Line count, emotions and voice references
# ---------------------------------------------------------------------------------------------

def test_line_count_matches_qa(plan):
    assert len(plan["lines"]) == plan["qa"]["voice"]["lines"] == 29


def test_every_line_emotion_has_a_reference(plan):
    emotions = plan["voice"]["emotion_to_ref"]
    for line in plan["lines"]:
        assert line["emotion"] in emotions, f"{line['id']} emotion {line['emotion']!r} has no reference"


def test_voice_refs_exist_on_disk(plan):
    refs_dir = Path(plan["voice"]["refs_dir"])
    assert refs_dir.is_dir(), f"refs_dir missing: {refs_dir}"
    for emotion, stem in plan["voice"]["emotion_to_ref"].items():
        candidates = [p for p in refs_dir.glob(f"{stem}.*") if p.suffix.lower() == ".wav"]
        assert candidates, f"reference for {emotion!r} ({stem}) not found in {refs_dir}"
