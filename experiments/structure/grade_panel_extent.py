"""Compare relative and individual panel support on independent image outputs."""

import argparse
import json
from pathlib import Path

from score_stitch_program import reference

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_novel_counts as model
from experiments.structure import draw_panel_extent as src
from experiments.structure import grade_blind_radius as paired_score
from experiments.structure import grade_chord_frame as control
from experiments.structure.grade_chord_frame import BASE, FIELDS, assess, attach

SPEC = src.SPEC
STUDY = "grade_panel_extent"
PAIRS = (("relative", "solo"), ("relative", "free"), ("solo", "free"))


def grade(items, sig, ref, pilot):
    changed, prev, dec, draw, v = items
    if (
        changed["input"] != [sig[2], draw["input"], sig[3]]
        or prev["input"][1:3] != sig[2:4]
        or prev["input"][6] != sig[4]
    ):
        raise ValueError("Parents changed")
    base = draw["drawings"][draw["owners"]["joint"]]["entries"]["separate"]
    declaration = attach(dec["base"], dec["interval"])
    if base["rules"] != dec["base"] or set(changed["entries"]) != set(src.ARMS[1:]):
        raise ValueError("Parent instructions changed")
    target = old.structure(json.loads(ref["geometry_text"]))
    gt = reference(ref)
    top = v["levels"]
    free = {k: prev["scores"]["keep"][k] for k in FIELDS}
    scores = {"free": free}
    proof = {}
    if pilot:
        test, _ = assess(base, declaration, top, ref, target, gt)
        if test != free:
            raise ValueError("Control drift")
    for k, entry in changed["entries"].items():
        src.unchanged(base["drawing"], entry["drawing"])
        if base["rules"] != entry["rules"]:
            raise ValueError("Different rules")
        scores[k], proof[k] = assess(entry, declaration, top, ref, target, gt)
    return {
        "scores": scores,
        "proof": proof,
        "unseen": v["unseen"],
        "novel": v["novel"],
        "exact": top["exact"],
        "miss": int(top["exact"] and not free["complete"]),
    }


def decision(sums, n):
    p = sums["relative"]
    return int(
        p["complete"] > max(sums[t]["complete"] for t in ("free", "solo"))
        and control.gate(sums["free"], p, n)
    )


def tables(rows):
    totals = []
    pairs = []
    gate = []
    for group, n in (
        ("all", 500),
        ("unseen", 111),
        ("novel", 42),
        ("exact", 177),
        ("miss", 59),
    ):
        sub = [r["scores"] for r in rows if group == "all" or r[group]]
        if len(sub) != n:
            raise ValueError("Group drift")
        sums = {k: {f: sum(r[k][f] for r in sub) for f in FIELDS} for k in src.ARMS}
        head = {"group": group, "n": n}
        for k, s in sums.items():
            totals.append(
                {
                    **head,
                    "arm": k,
                    **s,
                    **{f: round(s[f] / n) for f in paired_score.MEANS},
                }
            )
        for a, b in PAIRS:
            pairs.extend(paired_score.contrast(sub, a, b, head))
        if group == "all":
            gate.append({"arm": "relative", "pass": decision(sums, n)})
    return {
        "panel_extent_scores.csv": totals,
        "panel_extent_pairs.csv": pairs,
        "panel_extent_gate.csv": gate,
    }


def run(root, paired, refs, published):
    old.private(root)
    cohort = old.cohort(paired, refs)
    pred = root / src.STUDY
    tag = old.read(pred / "protocol.json")
    if (
        tag["code"] != old.digest(Path(src.__file__))
        or tag["spec"] != old.digest(SPEC)
        or tag["fit"] != old.digest(root / src.fit_frame.STUDY / "full/done.json")
        or tag["paired"] != old.digest(paired / "paired.json")
        or tag["archives"] != src.ARCHIVES
        or tag["fit_code"] != old.digest(Path(src.fit_frame.__file__))
        or tag["control"] != old.digest(Path(src.replay.__file__))
    ):
        raise ValueError("Changed predictions")
    archives = {src.STUDY: old.digest(pred / "all/done.json"), **BASE}
    arc = [(root / k, old.bind(root / k, h)) for k, h in archives.items()]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": archives,
        "paired": tag["paired"],
        "refs": old.digest(refs),
        "draw": tag["code"],
        "control": old.digest(Path(control.__file__)),
        "paired_score": old.digest(Path(paired_score.__file__)),
        "helper": old.digest(Path(model.__file__)),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Changed inputs")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            items = [old.checked(p, idx, i) for p, idx in arc]
            z = grade(items, sig, cohort[i - 1], i <= 8)
            rows.append({"rank": i, "input": sig, **z})
            if i % 25 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
