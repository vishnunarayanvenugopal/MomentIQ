import math

import assemble_explainer as A


def py_eval(expr: str, t: float) -> float:
    return eval(expr.replace("pow(", "_pow(").replace("clip(", "_clip("), {"_pow": math.pow, "_clip": lambda x, lo, hi: min(max(x, lo), hi), "t": t})


def test_keyframes_land_on_the_narration(plan, frozen):
    slots, _ = frozen
    keys = A.presenter_keyframes(plan, slots)
    assert [k[1] for k in keys] == ["hero", "dock", "hero", "dock"]
    s1, s7 = slots[0], slots[6]
    assert keys[0][0] == s1.start
    assert abs(keys[1][0] - (s1.start + s1.at(0.08))) < 1e-9
    assert abs(keys[2][0] - (s7.start + s7.at(0.06))) < 1e-9
    assert keys == sorted(keys)


def test_expression_matches_python_mirror(plan, frozen):
    slots, _ = frozen
    keys = A.presenter_keyframes(plan, slots)
    ease = plan["presenter"]["ease_sec"]
    for f in ("cx", "cy", "d"):
        pts = A.presenter_values(plan, keys, f)
        expr = A.piecewise_expr(pts, ease)
        for t in (0.0, 1.0, keys[1][0] + 0.3, keys[1][0] + 0.6, 50.0, keys[2][0] + 0.3, keys[3][0] + 0.45, 150.0, 186.0):
            assert abs(py_eval(expr, t) - A.piecewise_value(pts, ease, t)) < 0.05   # the expression prints key times to 4 decimals: sub-pixel


def test_hero_then_dock_endpoints(plan, frozen):
    slots, _ = frozen
    keys = A.presenter_keyframes(plan, slots)
    cx, cy, d = A.presenter_geometry(plan, keys, 0.5)
    assert (cx, cy, d) == (1500, 470, 440)
    cx, cy, d = A.presenter_geometry(plan, keys, 60.0)
    assert (round(cx), round(cy), round(d)) == (1708, 822, 296)
    mid = A.presenter_geometry(plan, keys, keys[1][0] + 0.3)
    assert 296 < mid[2] < 440                                     # eased, not a jump
    assert A.presenter_geometry(plan, keys, slots[6].start + slots[6].at(0.15))[2] == 440   # scene 07 reveal hero


def test_glide_finishes_before_first_callout(plan, frozen):
    slots, _ = frozen
    keys = A.presenter_keyframes(plan, slots)
    ease = plan["presenter"]["ease_sec"]
    assert keys[1][0] + ease <= slots[0].start + slots[0].at(0.12) + 1e-6
    assert keys[3][0] + ease <= slots[6].start + slots[6].at(0.30) + 1e-6


def test_presenter_requirement_ladder():
    mk = lambda mode: A.PresenterLayer(mode, A.HERE, 380, {"cx": 190, "cy": 190, "r": 182})
    assert A.presenter_meets(None, "none") and not A.presenter_meets(None, "any")
    assert A.presenter_meets(mk("still"), "any") and A.presenter_meets(mk("still"), "still") and not A.presenter_meets(mk("still"), "lipsync")
    assert A.presenter_meets(mk("lipsync"), "lipsync") and A.presenter_meets(mk("lipsync"), "still")


def test_timeline_hash_variants_cover_spellings(frozen):
    assert len(set(A.timeline_hash_variants(frozen[0]))) == 4


def test_circle_mask_and_ring_geometry():
    mask = {"cx": 190, "cy": 190, "r": 182, "feather_px": 2}
    m = A.draw_presenter_mask(380, mask)
    assert m.getpixel((190, 190)) == 255 and m.getpixel((2, 2)) == 0 and m.getpixel((190, 4)) == 0
    ring = A.draw_presenter_ring(380, mask)
    assert ring.size == (380 + 2 * A.PRES_MARGIN,) * 2
    assert ring.getpixel((A.PRES_MARGIN + 190, A.PRES_MARGIN + 190))[3] == 0          # face area untouched
    assert ring.getpixel((A.PRES_MARGIN + 190, A.PRES_MARGIN + 190 - 183))[3] > 200   # the 4 px ring
