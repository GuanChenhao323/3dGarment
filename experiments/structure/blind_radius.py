"""Project predicted and equality programs from the same blind Free drawing."""

import argparse
import math
from functools import partial
from pathlib import Path
from unittest.mock import patch

import free_boundary_lengths as solver
from predict_receiver import solve
from score_stitch_program import parse_output

from experiments.structure import audit_novel_counts as old
from experiments.structure import closure_motion as motion
from experiments.structure import draw_novel_counts as model
from experiments.structure import predict_ease_veto as pred
from sewable.gen.stitch_program import compact

SPEC = Path("docs/blind-radius.md")
STUDY = "blind_radius"
ARCHIVES = {
    "draw": model.ARCHIVES["draw"],
    "neutral_joint": "352c7da2555545694c7e709fe46e6d526c96aa1b335c83edd208e315af7bc3a9",
    "predict_ease_veto": "bb55acd8db0d27436bfd7b813264681497c105d51288bddef196d421e7b440a2",
}
ARMS = ("early", "late", "wide", "equal10", "equalwide")
PARENTS = {"wide": "late", "equalwide": "equal10"}


def budget(shift):
    if shift is None:
        return 10.0
    if not math.isfinite(shift) or shift < 0:
        raise ValueError("Invalid early shift")
    return max(10.0, shift)


def geometry(d):
    if d["status"] != "ok":
        return None
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    if p is None:
        raise ValueError("Unparseable archived drawing")
    return p


def positions(p, anchor, sol, limit):
    if sol["status"] != "ok":
        return {"valid": 0, "status": sol["status"], "total": None}
    q = solver.restore(p, **sol["step"])
    local = motion.peak(p, q)
    if local > limit + 1e-5:
        raise ValueError("Local radius exceeded")
    return {"valid": 1, "status": "ok", "local": local, "total": motion.peak(anchor, q)}


def controls(n):
    return {"late": n["rules"]["separate"], "equal10": n["rules"]["equal"]}


def project(d, rules, radius):
    if radius != budget(radius):
        raise ValueError("Shrinking radius")
    with patch.object(solver, "optimize", partial(solver.optimize, budget=radius)):
        return solve(d, rules)


def evaluate(items, sig, pilot):
    draw, n, dec = items
    if (
        dec["input"] != [draw["input"], sig[0], n["input"]["joint_ease"]]
        or n["input"]["draw"] != sig[0]
        or n["input"]["plans"] != draw["input"]
    ):
        raise ValueError("Mismatched blind parents")
    x = draw["drawings"][draw["owners"]["joint"]]
    a = x["entries"]["separate"]
    d = x["free"]["drawing"]
    p = geometry(d)
    if p is None:
        raise ValueError("Frozen neutral cohort no longer complete")
    y = geometry(a["drawing"])
    rules = controls(n)
    if (
        a["rules"] != rules["late"]
        or dec["base"] != rules["late"]
        or rules["equal10"] != [0] * len(p.stitches)
        or len(p.stitches) != len(a["rules"])
    ):
        raise ValueError("Different instructions")
    if (
        y is not None
        and a["drawing"]["geometry"]["stitches"] != d["geometry"]["stitches"]
    ):
        raise ValueError("Changed operands")
    small = {"late": n["solutions"]["separate"], "equal10": n["solutions"]["equal"]}
    if pilot:
        if project(d, rules, 10.0) != small:
            raise ValueError("Original late projections changed")
        if (
            y is not None
            and project(a["drawing"], {"early": a["rules"]}, 10.0)["early"]
            != a["solution"]
        ):
            raise ValueError("Original early projection changed")
    scores = {"early": positions(y, p, a["solution"], 10.0)}
    radius = budget(scores["early"]["total"])
    large = project(d, rules, radius) if radius > 10 else small
    new = {k: large[v] for k, v in PARENTS.items()}
    for k, sol in {**small, **new}.items():
        scores[k] = positions(p, p, sol, radius if k in PARENTS else 10.0)
    return {
        "radius": radius,
        "scores": scores,
        "solutions": new,
        "decl": pred.attach(a["rules"], dec["interval"]),
    }


def tables(rows):
    data = []
    for k in ARMS:
        valid = [z["scores"][k] for z in rows if z["scores"][k]["valid"]]
        data.append(
            {
                "arm": k,
                "n": len(rows),
                "valid": len(valid),
                "failed": len(rows) - len(valid),
                "enlarged": sum(z["radius"] > 10 for z in rows) if k in PARENTS else 0,
                "over10": sum(t["total"] > 10.00001 for t in valid),
                **{
                    f + "_um": round(1000 * sum(t[f] for t in valid) / len(valid))
                    if valid
                    else "na"
                    for f in ("total", "local")
                },
            }
        )
    return {"blind_radius_motion.csv": data}


def run(root, published):
    old.private(root)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "motion": old.digest(Path(motion.__file__)),
        "attach": old.digest(Path(pred.__file__)),
        "helpers": model.signature(
            (
                "predict_receiver",
                "free_pair_readout",
                "run_free_boundary",
                "free_boundary_lengths",
                "shared_lengths",
            )
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Stale source")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [f[f"case_{i:03d}.json"] for _, f in arc]
            items = [old.checked(d, f, i) for d, f in arc]
            z = evaluate(items, sig, i <= 8)
            rows.append({"rank": i, "input": sig, **z})
            if i % 25 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
