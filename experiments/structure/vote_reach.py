"""Check whether the extra voted graphs can support the intended seam lengths."""

import argparse
import json
from pathlib import Path

from audit_edge_assignment import classify
from edge_assignment_gap import inspect
from free_boundary_lengths import optimize, restore
from minimum_seam_radius import isolated
from ordered_maps import alternatives, bounds, local_scores
from score_coupled_images import displacement
from score_rule_recovery import expected
from score_stitch_program import reference
from screen_panel_edits import lengths
from solve_local_seam_graph import residual

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_graph_vote as draw
from experiments.structure import draw_novel_counts as model
from experiments.structure import grade_graph_vote as grade
from sewable.gen.stitch_program import expand

SPEC = Path("docs/vote-reach.md")
STUDY = "vote_reach"
ARCHIVES = {
    grade.STUDY: "c8df1be7cf15ecef87f07f7a431ba0cbaa8e62bb2aeaa77b2894ed2666858de7",
    draw.STUDY: "5c9fd19f577f259b06ca1e567608f4c49b525d61a12335cb5a4c29aad96fe937",
    "draw": draw.ARCHIVES["draw"],
    "neutral_joint": draw.ARCHIVES["neutral_joint"],
    "predict_ease_veto": draw.ARCHIVES["predict_ease_veto"],
}
FIELDS = (
    "endpoint",
    "gather",
    "other",
    "direction",
    "feasible",
    "program",
    "compatible",
    "projected",
    "both",
)


def selected(z):
    a, b = z["scores"]["vote_late"], z["scores"]["first_late"]
    return bool(a["incidence"] and not b["incidence"] and grade.stage(a) == "matching")


def transfer(m, stitches, truth):
    ops = []
    for a, b, _ in stitches:
        if a not in m:
            continue
        x, y = m[a], m[b]
        kind, donor, val, _ = truth[tuple(sorted((x, y)))]
        if donor == y:
            a, b = b, a
        elif donor != x:
            raise ValueError("Unknown donor")
        ops.append([kind, a, b] if kind == "seam_equal" else [kind, a, b, val])
    if not ops or 2 * len(ops) != len(m):
        raise ValueError("Incomplete component")
    return ops


def feasible(p, ops):
    sol = optimize(p, ops, turn=True, hard=True)
    if sol is None:
        return False, None
    q = restore(p, sol)
    radius = sol["radius"]
    if (
        max(residual(q, op) for op in ops) > 3.00001
        or displacement(p, q) > radius + 1e-5
    ):
        raise ValueError("Invalid length witness")
    return radius <= 10.000001, sol


def evaluate(items, sig, ref):
    z, pred, raw, n, dec = items
    if (
        z["input"][0] != sig[1]
        or z["input"][3] != sig[2]
        or pred["input"][4:] != sig[2:]
    ):
        raise ValueError("Wrong draft")
    if not selected(z):
        return {"selected": 0}
    owner = pred["owners"]["vote"]
    if owner == "joint":
        d = raw["drawings"][raw["owners"]["joint"]]["free"]["drawing"]
        decl = draw.ease.attach(dec["base"], dec["interval"])
        sol = n["solutions"]["separate"]
    else:
        e = pred["entries"][owner]
        d, decl, sol = e["drawing"], e["decl"], e["solutions"]["separate"]
    obj = d["geometry"]
    p = draw.neutral.geometry(d)
    gt, graph = reference(ref)
    g = old.structure(obj)
    t = old.structure(json.loads(ref["geometry_text"]))
    top = old.compare(g, t)
    score = z["scores"]["vote_late"]
    if not top["oriented"] or not score["valid"] or sol["status"] != "ok":
        raise ValueError("Expected original compatible drawing")
    witness = inspect(p, gt)
    reason = classify({**score, **top}, witness)
    if reason not in ("panel", "edge", "tied"):
        raise ValueError("Unresolved assignment")
    blocks = alternatives(g, t)
    truth = expected(gt, graph)
    ops = expand(obj, decl)
    q = restore(p, **sol["step"])
    lens = lengths(q, {u for a, b, _ in g[1] for u in (a, b)})
    details = []

    def check(m):
        requests = transfer(m, g[1], truth)
        moving, fixed = isolated(p, requests)
        gather = not any(requests[j][0] == "gather" for j in moving)
        other = not any(requests[j][0] != "gather" for j in moving)
        works, solution = (False, None) if fixed else feasible(p, requests)
        projected, program, both = local_scores(m, ops, lens, truth)
        if projected and not works:
            raise ValueError("Existing projection refutes exclusion")
        details.append(
            {
                "map": list(m.items()),
                "moving": moving,
                "fixed": fixed,
                "witness": solution,
            }
        )
        return [
            not moving,
            gather,
            other,
            not fixed,
            works,
            program,
            program and works,
            projected,
            both,
        ]

    stats = dict(zip(FIELDS, [a for a, _ in bounds(blocks, check)], strict=True))
    return {
        "selected": 1,
        "required": z["required"],
        "unseen": z["unseen"],
        "novel": z["novel"],
        "reason": reason,
        "cost": witness,
        "stats": stats,
        "details": details,
    }


def tables(rows):
    out = []
    for name, n in (("all", 22), ("required", 20), ("unseen", 6), ("novel", 2)):
        sub = [r for r in rows if r["selected"] and (name == "all" or r[name])]
        if len(sub) != n:
            raise ValueError("Changed group")
        counts = {
            k: sum(r["reason"] == k for r in sub) for k in ("panel", "edge", "tied")
        }
        total = {k: sum(r["stats"][k] for r in sub) for k in FIELDS}
        out.append(
            {
                "group": name,
                "n": n,
                **counts,
                **total,
                "coordinates": int(total["feasible"] * 2 < n),
            }
        )
    return {"vote_reach.csv": out}


def run(root, paired, refs, published):
    old.private(root)
    tag = old.read(root / grade.STUDY / "protocol.json")
    if tag["refs"] != old.digest(refs) or tag["paired"] != old.digest(
        paired / "paired.json"
    ):
        raise ValueError("Cohort drift")
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    cohort = old.cohort(paired, refs)
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "paired": tag["paired"],
        "refs": tag["refs"],
        "grade": old.digest(Path(grade.__file__)),
        "helpers": model.signature(
            (
                "ordered_maps",
                "minimum_seam_radius",
                "edge_assignment_gap",
                "audit_edge_assignment",
                "free_boundary_lengths",
                "score_rule_recovery",
                "solve_local_seam_graph",
                "screen_panel_edits",
            )
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Changed code")
    ids = [i for i in range(1, 501) if selected(old.checked(*arc[0], i))]
    if len(ids) != 22:
        raise ValueError("Unexpected eligibility")
    for part, ranks in (("first", ids[:2]), ("all", range(1, 501))):
        rows = []
        for i in ranks:
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            z = evaluate([old.checked(p, idx, i) for p, idx in arc], sig, cohort[i - 1])
            rows.append({"rank": i, "input": sig, **z})
        model.save(out, part, rows, published, tables(rows) if part == "all" else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "paired", "refs"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
