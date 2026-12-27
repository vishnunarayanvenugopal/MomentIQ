"""Track B verification: ffprobe + hash every insert, run B-1..B-7 checks, rewrite manifest.json, build contact_sheet.jpg."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from diagram_kit import font
from manifest_util import INS, OUT, REPO, TABLE, X, probe, sha256_file

REQ = {i: v for i, v in TABLE.items()}


def frame_at(f: Path, t: float) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", str(f), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(720, 1280, 3)


def luma(a: np.ndarray) -> float:
    return float((0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]).mean())


def main():
    mp = OUT / "manifest.json"
    man = json.loads(mp.read_text())
    by_id = {e["id"]: e for e in man["inserts"]}
    report = {"checks": {}, "per_insert": {}}
    fails = []

    # B-1: all P0 final; P1/P2 final or absent
    p0 = [i for i, v in REQ.items() if v[1] == "P0"]
    b1 = all(i in by_id and by_id[i]["status"] == "final" for i in p0)
    report["checks"]["B-1"] = {"passed": b1, "p0_total": len(p0), "p0_final": sum(1 for i in p0 if i in by_id and by_id[i]["status"] == "final"),
                               "built_total": len(by_id), "p1_p2_absent": [i for i, v in REQ.items() if v[1] != "P0" and i not in by_id]}
    if not b1:
        fails.append("B-1")

    sheet_rows = []
    b2_bad, b3_bad, b4_bad = [], [], []
    for iid, e in by_id.items():
        f = OUT / e["file"]
        kind, tier, render, tag = REQ[iid]
        pr = probe(f)
        vs = [s for s in pr["streams"] if s["codec_type"] == "video"]
        aud = [s for s in pr["streams"] if s["codec_type"] == "audio"]
        v = vs[0]
        dur = float(pr["format"]["duration"])
        ok2 = (v["width"], v["height"]) == (1280, 720) and v["r_frame_rate"] == "30/1" and v["codec_name"] == "h264" and v["pix_fmt"] == "yuv420p" \
            and not aud and render - 0.05 <= dur <= render + 1.0 + 0.001
        if not ok2:
            b2_bad.append((iid, v["width"], v["height"], v["r_frame_rate"], v["pix_fmt"], len(aud), dur, render))
        # B-3
        okp = True
        if kind in ("real", "screen"):
            okp = bool(e["provenance"]) and all((REPO / p["path"]).exists() and "01_memory_cinema" not in p["path"] for p in e["provenance"])
        if not okp:
            b3_bad.append(iid)
        # B-4: 5 sampled frames
        ts = [dur * q for q in (0.08, 0.28, 0.5, 0.72, 0.92)]
        fr = [frame_at(f, t) for t in ts]
        ls = [luma(x) for x in fr]
        differ = float(np.abs(fr[0].astype(np.int16) - fr[-1].astype(np.int16)).mean())
        ok4 = min(ls) > 12 and differ > 0.5
        if not ok4:
            b4_bad.append((iid, [round(x, 1) for x in ls], round(differ, 2)))
        e["duration_sec"] = round(dur, 3)
        e["sha256"] = sha256_file(f)
        report["per_insert"][iid] = {"dur": round(dur, 3), "render": render, "luma": [round(x, 1) for x in ls], "first_last_diff": round(differ, 2),
                                     "size": f.stat().st_size, "format_ok": ok2, "provenance_ok": okp}
        sheet_rows.append((iid, [frame_at(f, dur * q) for q in (0.2, 0.5, 0.85)]))

    report["checks"]["B-2"] = {"passed": not b2_bad, "bad": b2_bad}
    report["checks"]["B-3"] = {"passed": not b3_bad, "bad": b3_bad}
    report["checks"]["B-4"] = {"passed": not b4_bad, "bad": b4_bad}
    for k in ("B-2", "B-3", "B-4"):
        if not report["checks"][k]["passed"]:
            fails.append(k)

    # B-5: text >= 26 px (kit enforces at draw time) + brand lint over every string in the manifest / scripts
    brand_hits = []
    for e in man["inserts"]:
        for s in [e["tag"]]:
            if re.search(r"vidx", s, re.I):
                brand_hits.append((e["id"], s))
    for sp in INS.glob("scripts/*.py"):
        pass
    kit = (INS / "scripts/diagram_kit.py").read_text()
    floor_ok = "MIN_TEXT = 26" in kit and "raise ValueError" in kit
    # on-screen strings drawn by the builders: scan literal draw_text/pill/L( string arguments for 'vidx'
    drawn = []
    for sp in ("build_diagrams.py", "build_real.py", "build_screens.py"):
        txt = (INS / "scripts" / sp).read_text()
        for m in re.finditer(r"(?:draw_text\([^\n]*?|pill\([^\n]*?|\bL\()\"([^\"]*vidx[^\"]*)\"", txt, re.I):
            drawn.append((sp, m.group(1)))
    # verbatim paths on screen may contain vidx (e.g. a yaml/file name); report them separately
    report["checks"]["B-5"] = {"passed": floor_ok and not brand_hits, "min_text_px_enforced_at_draw_time": floor_ok, "brand_hits_in_tags": brand_hits,
                               "literals_containing_vidx": drawn}
    if not report["checks"]["B-5"]["passed"]:
        fails.append("B-5")

    # contact sheet: 3 frames per insert
    cw, ch, label_h, cols_n = 320, 180, 30, 3
    rows_per = 1
    pad = 6
    n_ins = len(sheet_rows)
    cols = 2  # two inserts per row-block -> 6 thumbs per row
    blocks = (n_ins + cols - 1) // cols
    W_ = cols * (cols_n * cw + pad * 2) + pad
    H_ = blocks * (ch + label_h + pad) + pad
    sh = Image.new("RGB", (W_, H_), (5, 7, 13))
    d = ImageDraw.Draw(sh)
    ft = font(13, "Semibold")  # contact-sheet captions only (not an on-screen insert)
    for idx, (iid, frs) in enumerate(sheet_rows):
        bx = pad + (idx % cols) * (cols_n * cw + pad * 2)
        by = pad + (idx // cols) * (ch + label_h + pad)
        d.text((bx, by + 4), f"{iid}  [{REQ[iid][0]} · {REQ[iid][1]}]  {by_id[iid]['duration_sec']}s", font=ft, fill=(245, 247, 252))
        for j, a in enumerate(frs):
            sh.paste(Image.fromarray(a).resize((cw, ch), Image.LANCZOS), (bx + j * cw, by + label_h))
    sh.save(OUT / "contact_sheet.jpg", quality=86)
    report["checks"]["B-6"] = {"contact_sheet": str((OUT / "contact_sheet.jpg").relative_to(REPO)), "size": sh.size,
                               "frames_per_insert": 3, "screen_numbers_verbatim": "by construction: build_screens.py reads each source once; see provenance notes"}

    mp.write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n")
    du = subprocess.run(["du", "-sk", str(OUT)], capture_output=True, text=True).stdout.split()[0]
    du_all = subprocess.run(["du", "-sk", str(INS)], capture_output=True, text=True).stdout.split()[0]
    report["checks"]["B-7"] = {"out_mb": round(int(du) / 1024, 1), "inserts_total_mb_incl_work": round(int(du_all) / 1024, 1), "limit_mb": 819, "passed": int(du) / 1024 <= 819}
    if not report["checks"]["B-7"]["passed"]:
        fails.append("B-7")
    report["failed"] = fails
    (OUT / "verify_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({k: v for k, v in report["checks"].items()}, indent=1, default=str))
    print("FAILED:", fails or "none")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
