"""Replay Height failure transitions and screen the actual transferred instructions."""

import argparse
from collections import Counter
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_count_transfer as grade
from experiments.structure import height_motion as motion
from sewable.gen.stitch_program import expand

pred = grade.pred
store = grade.store
STUDY = "count_transfer_motion"
SPEC = Path("docs/count-transfer-motion.md")
ARCHIVES = {
    grade.STUDY: "e73183149fdf3a1d5aba68c3817165c3cf6ada9acc48e64825b7d0b73d2ec34e",
    pred.STUDY: "a4fd6ca86609126058dcb71f982abc118c5d6cd534952a342fcec2f57d0bb88d",
    motion.STUDY: "e3b5b8be3dc31f9f8cdc78dbcf01b7aeea3d43152d994652287625f705700603",
    **pred.INPUTS,
}


def stop(s):
    if not s["valid"]:
        raise ValueError("Unexpected failed generation")
    if not s["complete"]:
        return "incomplete"
    if not s["full_rule"]:
        return "wrong_program"
    if not s["t2"]:
        return "seams"
    if not s["verified"]:
        return "cut_or_match"
    if not s["self_pass"]:
        return "self"
    if not s["joint"]:
        raise ValueError("Missing stop")
    return "joint"


def evaluate(i, items, sig):
    result, choice, screen, source, draft = items
    if (
        result["input"][pred.STUDY] != sig[pred.STUDY]
        or any(
            v["input"][pred.drawing.STUDY] != sig[pred.drawing.STUDY]
            for v in (result, choice, screen)
        )
        or any(
            v["input"]["height_draw"] != sig["height_draw"] for v in (result, choice)
        )
    ):
        raise ValueError("Wrong drawing")
    a, b = [result["scores"][k] for k in ("predicted", "aligned")]
    if a["complete"] != b["complete"]:
        raise ValueError("Changed match")
    z = {"original": stop(a), "aligned": stop(b)}
    if z["aligned"] != "seams":
        return z
    _, entry = pred.source([source, draft], sig)
    obj = entry["drawing"]["geometry"]
    p = motion.parse_output(motion.compact(obj), "geometry")[0]
    commands = expand(obj, choice["rules"]["aligned"])
    q = motion.restore(p, **choice["solutions"]["aligned"]["step"])
    bad = sum(motion.residual(q, op) > 3 for op in commands)
    if bad != b["self_bad"] or not bad:
        raise ValueError("Unexpected residual")
    result = motion.optimize(p, commands, turn=True, hard=True)
    radius = None if result is None else result["radius"]
    if motion.band(screen["radius"]) != screen["band"]:
        raise ValueError("Reference drift")
    return {
        **z,
        "new": int(not a["full_rule"]),
        "emitted": motion.band(radius),
        "reference": screen["band"],
        "radius": radius,
        "exact_radius": screen["radius"],
        "peak_um": b["peak_um"],
        "bad": bad,
    }


def tables(rows):
    seq = Counter((r["original"], r["aligned"]) for r in rows)
    misses = [r for r in rows if r["aligned"] == "seams"]
    cross = Counter((r["new"], r["emitted"], r["reference"]) for r in misses)
    if len(rows) != 500 or len(misses) != 19 or sum(r["new"] for r in misses) != 2:
        raise ValueError("Different endpoint")
    return {
        "count_transfer_stops.csv": [
            {"original": a, "aligned": b, "n": n} for (a, b), n in sorted(seq.items())
        ],
        "count_transfer_motion.csv": [
            {"new": k, "emitted": a, "reference": b, "n": n}
            for (k, a, b), n in sorted(cross.items())
        ],
    }


def run(root, full, published):
    info = read(root / motion.STUDY / "protocol.json")
    if (
        info["code"] != digest(Path(motion.__file__))
        or info["archives"][pred.drawing.STUDY] != ARCHIVES[pred.drawing.STUDY]
    ):
        raise ValueError("Motion screen drift")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "modules": [digest(Path(q.__file__)) for q in (motion, grade, pred, store)],
        "helpers": signature(
            ("free_boundary_lengths", "solve_local_seam_graph", "score_stitch_program")
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    elif not published:
        arc = store.old.bind(root / grade.STUDY, ARCHIVES[grade.STUDY])
        for i in range(1, 501):
            r = store.old.checked(root / grade.STUDY, arc, i)
            if stop(r["scores"]["aligned"]) == "seams":
                other = {k: store.old.bind(root / k, h) for k, h in ARCHIVES.items()}
                sig = {k: v[f"case_{i:03d}.json"] for k, v in other.items()}
                probe = evaluate(
                    i,
                    [store.old.checked(root / k, v, i) for k, v in other.items()],
                    sig,
                )
                if "radius" not in probe:
                    raise ValueError("No test")
                print("first motion probe passed")
                break
    store.stage(root, STUDY, tag, full, published, evaluate, tables)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    for k in ("full", "published"):
        parser.add_argument("--" + k, action="store_true")
    run(**vars(parser.parse_args()))
