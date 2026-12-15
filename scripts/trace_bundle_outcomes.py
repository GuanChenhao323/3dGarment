"""Decompose structural changes, full verification and reference-only substitutions."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from seam_fragments import signature

ARMS = ("joint", "fixed", "aligned_program")
METRICS = ("complete", "t2", "strict", "verified", "joint", "exact_verified")
GATES = (
    "generation",
    "incomplete",
    "execution",
    "residual",
    "cut",
    "seam",
    "rematch",
    "verified",
)


def stage(raw, v):
    if not raw["valid"]:
        return "generation"
    if not raw["complete"]:
        return "incomplete"
    if not v["valid"]:
        return "execution"
    if not v["directed"]:
        return "residual"
    if v["t1_fail"]:
        return "cut"
    if not v["t2"]:
        return "seam"
    if not v["stable_cut"]:
        return "rematch"
    return "verified"


def label(left, right):
    return ("neither", "gain", "loss", "both")[2 * int(left) + int(right)]


def inspect(g, c, e):
    q = e["results"]
    a = c["claims"]["predicted"]
    if (
        a["complete"] != q["joint_raw"]["complete"]
        or a["full_rule"] != q["joint_predicted"]["full_rule"]
    ):
        raise ValueError("Raw agreement changed")
    strata = (
        "incomplete"
        if not a["complete"]
        else "role"
        if not a["full_side"]
        else "amount"
        if not a["full_rule"]
        else "correct"
    )
    outcomes = {}
    for arm in ARMS:
        raw = q[arm + "_raw"]
        t = g["results"][arm]
        score = {k: t[k] for k in ("incidence", "exact")}
        score["complete"] = raw["complete"]
        for m in ("predicted", "declared", "equal", "raw"):
            v = q[arm + "_" + m]
            gate = stage(raw, v)
            if (
                int(gate == "verified") != v["verified"]
                or v["exact_verified"] != v["verified"] * t["exact"]
                or v["joint"] != v["verified"] * v["own"] * v["full_rule"]
            ):
                raise ValueError("Inconsistent gates")
            score[m] = {**{k: v[k] for k in METRICS}, "stage": gate}
        outcomes[arm] = score
    return {"stratum": strata, "outcomes": outcomes}


def transfer(g, left, right):
    result = {}
    for k in METRICS:

        def value(row, which, metric=k):
            arm, method = which
            z = row["outcomes"][arm]
            return z["complete"] if metric == "complete" else z[method][metric]

        a = [value(r, left) for r in g]
        b = [value(r, right) for r in g]
        diff = [x - y for x, y in zip(a, b, strict=True)]
        result[k + "_old"] = sum(a)
        result[k + "_new"] = sum(b)
        result[k + "_gain"] = diff.count(-1)
        result[k + "_loss"] = diff.count(1)
    return result


def tables(rows):
    counts = []
    changes = []
    oracle = []
    for arm in ARMS:
        for policy in ("raw", "equal", "predicted", "declared"):
            group = [r["outcomes"][arm][policy] for r in rows]
            stages = {k: sum(v["stage"] == k for v in group) for k in GATES}
            counts.append(dict(arm=arm, method=policy, n=len(rows), **stages))
        if arm == "joint":
            continue
        for k in ("incidence", "exact", "complete"):
            for t in ("all", "neither", "gain", "loss", "both"):
                g = [
                    r
                    for r in rows
                    if t == "all"
                    or label(r["outcomes"][arm][k], r["outcomes"]["joint"][k]) == t
                ]
                changes.append(
                    dict(
                        control=arm,
                        metric=k,
                        support=t,
                        n=len(g),
                        **transfer(g, (arm, "predicted"), ("joint", "predicted")),
                    )
                )
    for tag in ("all", "incomplete", "role", "amount", "correct"):
        g = [r for r in rows if tag == "all" or r["stratum"] == tag]
        stages = {
            "declared_" + k: sum(
                r["outcomes"]["joint"]["declared"]["stage"] == k for r in g
            )
            for k in GATES
        }
        oracle.append(
            dict(
                support=tag,
                n=len(g),
                **stages,
                **transfer(g, ("joint", "predicted"), ("joint", "declared")),
            )
        )
    return {"gates.csv": counts, "paths.csv": changes, "oracle.csv": oracle}


def run(root, out, first):
    part = "first" if first else "all"
    gm, gf = inputs(root / "grade", "all", "grade_boundary_bundles")
    cm, cf = inputs(root / "claims", "all", "score_bundle_claims")
    em, ef = inputs(root / "evaluation", part, "evaluate_boundary_bundles")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and gm["refs"] == em["refs"] == cm["refs"]
        and cm["grade"] == digest(root / "grade/all/done.json")
        and em["grade"] == digest(root / "grade/protocol.json")
    ):
        raise ValueError("Cohort drift")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "evaluate_boundary_bundles",
                    "score_bundle_claims",
                    "grade_boundary_bundles",
                    "draw_port_stream",
                )
            ),
            "claims": digest(root / "claims/all/done.json"),
            "evaluation": digest(root / "evaluation/protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "trace_bundle_outcomes")[1]
    rows = []
    files = {}
    for i in range(113, 121 if first else 501):
        k = f"case_{i:03d}.json"
        g = checked(root / "grade", gf, i)
        c = checked(root / "claims", cf, i)
        e = checked(root / "evaluation", ef, i)
        if e["grade"] != gf[k] or e["tags"] != g["tags"] or c["tags"] != g["tags"]:
            raise ValueError("Wrong order")
        row = dict(
            rank=i, source=stamp, claims=cf[k], evaluation=ef[k], **inspect(g, c, e)
        )
        if pilot and i <= 120 and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / k, row)
        files[k] = digest(out / k)
        rows.append(row)
    finish(out, part, files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
