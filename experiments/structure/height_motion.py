"""Identify necessary motion for exact requests on sealed Height proposals."""

import argparse
import math
from collections import Counter
from pathlib import Path

from compare_visible_repairs import pair
from free_boundary_lengths import optimize, restore
from predict_stitch_program import digest, read
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from experiments.structure import height_interventions as repair
from experiments.structure import projection_barriers as bounds
from sewable.gen.stitch_program import compact

STUDY = "height_motion"
SPEC = Path("docs/height-motion.md")
ARCHIVES = {
    "draw_height_programs": "b78431e620a1f460d239ab21b70d7a18a8ac986b700f94e964c993071b839fd9",
    "height_interventions": "af1e2106d8742ee8236ba9ab454874f9002bb34595a8363bd71a9e301f67f1cf",
}
STAGES = (
    "incomplete",
    "free",
    "fixed",
    "closure",
    "coupled",
    "residual",
    "cut",
    "rematch",
    "other",
    "pass",
)
BANDS = ("r10", "r15", "r20", "r30", "more", "infeasible")


def band(radius):
    if radius is None:
        return "infeasible"
    if radius < 0 or not math.isfinite(radius):
        raise ValueError("Invalid radius")
    return next(
        ("r" + str(r) for r in (10, 15, 20, 30) if radius <= r + 0.00001), "more"
    )


def outcome(reason, z):
    if reason != "screen":
        if not z["over"] or z["joint"]:
            raise ValueError("Successful result excluded")
        return reason
    if z["over"]:
        return "residual"
    if z["t1_fail"]:
        return "cut"
    if not z["stable_cut"]:
        return "rematch"
    return "pass" if z["joint"] else "other"


def evaluate(items, sig):
    draft, check = items
    if check["input"]["draw_height_programs"] != sig["draw_height_programs"]:
        raise ValueError("Changed drawing")
    info = {k: check[k] for k in ("novel", "unseen", "category")}
    proof = check["proof"]
    z = check["scores"]["exact"]
    if proof is None:
        if z["complete"] or z["joint"] or info["category"] != "incomplete":
            raise ValueError("Missing repair")
        return {**info, "reason": "incomplete"}
    entry = draft["entries"][draft["owners"]["height"]]
    obj = entry["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    ops = proof["commands"]["exact"]
    sites = proof["sites"]
    sol = proof["solutions"]["exact"]
    if (
        not z["complete"]
        or not z["full_rule"]
        or sol["status"] != "ok"
        or len(sites) != len(ops)
        or [pair(*op[1:3]) for op in ops]
        != sorted(pair(a, b) for a, b, _ in obj["stitches"])
    ):
        raise ValueError("Changed sites")
    q = restore(p, **sol["step"])
    bad = [i for i, op in enumerate(ops) if residual(q, op) > 3]
    if len(bad) != z["over"] or len(bad) != z["self_bad"]:
        raise ValueError("Changed residuals")
    hard = optimize(p, ops, turn=True, hard=True)
    radius = None if hard is None else hard["radius"]
    key = band(radius)
    obstruction = bounds.barriers(p, ops, key != "r10")
    if not set(obstruction["fixed"]) <= set(bad) or not set(
        obstruction["closure"]
    ) <= set(bad):
        raise ValueError("Excluded a fulfilled request")
    reason = outcome(obstruction.pop("reason"), z)
    return {
        **info,
        "reason": reason,
        "band": key,
        "radius": radius,
        "sites": sites,
        "types": [op[0] for op in ops],
        "bad": bad,
        **obstruction,
    }


def gate(t):
    fail = t["n"] - t["incomplete"] - t["pass"]
    motion = sum(t[k] for k in ("fixed", "closure", "coupled"))
    inside = fail - motion - t["free"]
    return {
        "fail": fail,
        "free": t["free"],
        "motion": motion,
        "inside": inside,
        "focus": "coordinates"
        if 2 * t["free"] >= fail
        else "degrees"
        if motion > inside
        else "projection"
        if inside > motion
        else "tie",
    }


def tables(rows):
    designs = []
    sites = []
    for group, n in (
        ("all", 500),
        ("unseen", 111),
        ("novel", 42),
        ("correct", 96),
        ("role", 24),
        ("amount", 47),
        ("mixed", 22),
    ):
        seq = [
            r
            for r in rows
            if group == "all"
            or (r[group] if group in ("novel", "unseen") else r["category"] == group)
        ]
        c = Counter(r["reason"] for r in seq)
        b = Counter(r["band"] for r in seq if r["reason"] != "incomplete")
        if (
            len(seq) != n
            or sum(b.values()) + c["incomplete"] != n
            or not set(c) <= set(STAGES)
        ):
            raise ValueError("Changed population")
        designs.append(
            {
                "group": group,
                "n": n,
                **{k: c[k] for k in STAGES},
                **{k: b[k] for k in BANDS},
            }
        )
        if group not in ("all", "unseen", "novel"):
            continue
        for kind in bounds.KINDS:
            for site in ("keep", "role", "amount"):
                counts = Counter()
                for r in seq:
                    for j, (k, s) in enumerate(
                        zip(r.get("types", []), r.get("sites", []), strict=True)
                    ):
                        if (kind, site) != (k, s):
                            continue
                        counts["total"] += 1
                        for x in ("bad", "fixed", "free", "closure"):
                            counts[x] += int(j in r[x])
                sites.append(
                    {
                        "group": group,
                        "kind": kind,
                        "site": site,
                        **{
                            x: counts[x]
                            for x in ("total", "bad", "fixed", "free", "closure")
                        },
                    }
                )
    if designs[0]["pass"] != 104:
        raise ValueError("Wrong control count")
    return {
        "height_motion_designs.csv": designs,
        "height_motion_sites.csv": sites,
        "height_motion_gate.csv": [gate(designs[0])],
    }


def run(root, full, published):
    a, b = [read(root / k / "protocol.json") for k in ARCHIVES]
    if (
        a["paired"] != b["paired"]
        or b["archives"]["draw_height_programs"] != ARCHIVES["draw_height_programs"]
        or b["code"] != digest(Path(repair.__file__))
    ):
        raise ValueError("Changed parent")
    tag = {
        "archives": ARCHIVES,
        "paired": a["paired"],
        "refs": b["refs"],
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "modules": [digest(Path(k.__file__)) for k in (bounds, repair, repair.draw)],
        "helpers": signature(
            (
                "free_boundary_lengths",
                "seam_reach",
                "minimum_seam_radius",
                "shared_lengths",
                "score_stitch_program",
                "solve_local_seam_graph",
            )
        ),
    }
    if full:
        repair.draw.old.base.check(root / STUDY, "first")
    repair.draw.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
