"""Attribute within-drawing verification discordance to errors and role differences."""

import argparse
from collections import Counter
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand


def role(op):
    return (op[0], None if op[0] == "seam_equal" else tuple(op[1]))


def audit(x, c, e, z):
    owner = x["owners"]["program"]
    d = x["entries"][owner]
    ctrl = c["entries"][owner]
    obj = d["drawing"]["geometry"]
    truth = e["proof"][owner]["initial"]["ops"]
    p = parse_output(compact(obj), "geometry")[0]
    plans = {
        m: {pair(*o[1:3]): o for o in expand(obj, lst)}
        for m, lst in (
            ("predicted", d["codes"]["predicted"]),
            ("lookup", ctrl["codes"]["lookup"]),
        )
    }
    steps = {**d["solutions"], **ctrl["solutions"]}
    draws = {
        m: restore(
            p, **steps["predicted" if m == "predicted" else ctrl["owners"][m]]["step"]
        )
        for m in plans
    }
    if len(truth) != len(p.stitches):
        raise ValueError("Verification without complete input")
    counts = Counter()
    proof = []
    for op in truth:
        key = pair(*op[1:3])
        y = plans["predicted"][key]
        t = plans["lookup"][key]
        changes = role(y) != role(t)
        counts["differences"] += int(changes)
        counts["ease_change"] += int(changes and y[0] == "ease")
        counts["gather_change"] += int(changes and "gather" in (y[0], t[0]))
        counts["amount_change"] += int(
            not changes and y[0] == "gather" and y[3] != t[3]
        )
        counts["target_ease"] += int(op[0] == "ease")
        counts["target_gather"] += int(op[0] == "gather")
        delta = {m: residual(q, op) for m, q in draws.items()}
        for m in plans:
            counts[m + "_bad"] += int(delta[m] > 3)
        if max(delta.values()) > 3:
            counts["at_predicted_ease"] += int(y[0] == "ease")
            counts["at_gather_change"] += int(changes and "gather" in (y[0], t[0]))
            counts["at_true_ease"] += int(op[0] == "ease")
            counts["at_true_equal"] += int(op[0] == "seam_equal")
            counts["at_true_gather"] += int(op[0] == "gather")
            counts["at_role_error"] += int(role(y) != role(op))
            proof.append({"target": op, "predicted": y, "lookup": t, "residual": delta})
    for m in plans:
        v = z["results"]["program_" + m]
        if not v["complete"] or v["over"] != counts[m + "_bad"]:
            raise ValueError("Mismatch in original failures")
        counts[m + "_full"] = v["full_rule"]
        counts[m + "_joint"] = v["joint"]
        counts[m + "_t2"] = v["t2"]
        counts[m + "_t1"] = v["t1_fail"]
    counts["only_ease_changed"] = int(
        counts["differences"] > 0
        and counts["differences"] == counts["ease_change"]
        and not counts["gather_change"]
        and not counts["amount_change"]
    )
    counts["has_ease_change"] = int(counts["ease_change"] > 0)
    counts["has_gather_change"] = int(counts["gather_change"] > 0)
    return {"counts": dict(counts), "proof": proof}


def tables(rows):
    data = []
    for k in ("predicted", "lookup"):
        g = [r["counts"] for r in rows if r["winner"] == k]
        if g:
            data.append(
                dict(
                    method=k,
                    n=len(g),
                    **{
                        key: sum(r.get(key, 0) for r in g)
                        for key in sorted({a for row in rows for a in row["counts"]})
                    },
                )
            )
    return {"scores.csv": data} if data else {}


def run(draw, ctrl, graded, checked_ctrl, joined, out, first):
    specs = [
        (draw, "draw_planned_stitches"),
        (ctrl, "control_planned_rules"),
        (graded, "evaluate_planned_stitches"),
        (checked_ctrl, "check_planned_controls"),
        (joined, "join_planned_rules"),
    ]
    sources = [inputs(p, "all", name)[1] for p, name in specs]
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "score_stitch_program",
                    "draw_port_stream",
                    "free_boundary_lengths",
                    "solve_local_seam_graph",
                    "compare_visible_repairs",
                )
            ),
            "sources": [digest(p / "all/done.json") for p, _ in specs],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "audit_planned_discordance")[1]
    rows = []
    files = {}
    for i in range(113, 501):
        z = checked(joined, sources[-1], i)
        a, b = (
            z["results"]["program_" + m]["verified"] for m in ("predicted", "lookup")
        )
        if a == b:
            continue
        name = f"case_{i:03d}.json"
        xf, cf, ef, kf, jf = (f[name] for f in sources)
        if pilot and name in pilot:
            r = checked(out, pilot, i)
        else:
            x, c, e, k = (
                checked(p, f, i)
                for (p, _), f in zip(specs[:-1], sources[:-1], strict=True)
            )
            if not (
                z["input"][:2] == [ef, kf]
                and k["input"] == [*e["input"], cf]
                and e["input"][0] == xf == c["input"]
            ):
                raise ValueError("Mixed sources")
            r = dict(
                rank=i,
                source=stamp,
                input=jf,
                winner="predicted" if a else "lookup",
                **audit(x, c, e, z),
            )
            record_json(out / name, r)
        files[name] = digest(out / name)
        rows.append(r)
        if first and len(rows) == 2:
            break
    finish(out, "first" if first else "all", files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("draw", "ctrl", "graded", "checked_ctrl", "joined", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
