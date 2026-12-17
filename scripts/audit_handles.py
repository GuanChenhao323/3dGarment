"""Revisit fixed-control exclusions using movable handles on the same predicted contours."""

import argparse
from pathlib import Path

from bound_free_seams import floor_gap
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from handle_reach import elevated, envelope
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from refine_seam_steps import frozen, interval
from score_stitch_program import parse_output
from seam_fragments import signature
from select_by_draft import ARMS, predictions
from solve_local_seam_graph import residual, vertices

FAMILIES = ("native", "cubic")
THRESHOLD = 3.00001


def ranges(p, op, pins, kind):
    points = []
    for ref in op[1:3]:
        e = p.edge(tuple(ref))
        r = [0.0 if k in pins else 10.0 for k in vertices(p, ref)]
        curve = elevated(e) if kind == "cubic" else e
        if abs(curve.length() - e.length()) > 1e-6:
            raise ValueError("Different base curve")
        points.append(envelope(curve, *r))
    low = floor_gap(op, *(a[:2] for a in points))
    high = floor_gap(op, *(a[2:] for a in points))
    if low > high + 1e-6:
        raise ValueError("Witness conflict")
    return {
        "low": low,
        "high": high,
        "ranges": points,
        "blocked": int(low > THRESHOLD),
        "uncertain": int(low <= THRESHOLD and high > 3),
    }


def measure(old, arm, text):
    v = old["counts"][arm]
    out = {
        "complete": v["complete"],
        "rejected": v["rejected"],
        "excluded": v.get("excluded", 0),
        "details": [],
    }
    if not v["complete"]:
        return out
    p = parse_output(text, arm)[0]
    pins = frozen(p)
    z = old["proof"][arm]
    for j, (op, g) in enumerate(zip(z["operations"], z["gaps"], strict=True)):
        if abs(residual(p, op) - g["errors"][0]) > 1e-6:
            raise ValueError("Wrong drawing")
        if "lower" not in g:
            if min(g["errors"]) > 3:
                raise ValueError("Missing seam")
            continue
        gap = floor_gap(op, *(interval(p, r, pins) for r in op[1:3]))
        if abs(gap - g["lower"]) > 1e-6:
            raise ValueError("Changed certificate")
        trials = {k: ranges(p, op, pins, k) for k in FAMILIES}
        if trials["cubic"]["low"] > trials["native"]["high"] + 1e-5:
            raise ValueError("Lost native witness")
        out["details"].append(
            {
                "index": j,
                "role": op[0],
                "fixed": int(gap > THRESHOLD),
                "gap": gap,
                "same_vertex": int(
                    bool(set(vertices(p, op[1])) & set(vertices(p, op[2])))
                ),
                **trials,
            }
        )
    if sum(e["fixed"] for e in out["details"]) != v["blocked_edges"]:
        raise ValueError("Different baseline")
    return out


def state(d, k):
    if not d["excluded"]:
        return "other"
    if any(x[k]["blocked"] for x in d["details"]):
        return "blocked"
    if any(x[k]["uncertain"] or x["same_vertex"] for x in d["details"]):
        return "uncertain"
    return "possible"


def tables(rows):
    scores = []
    seams = []
    for a in ARMS:
        g = [r[a] for r in rows]
        original = [e for d in g for e in d["details"] if e["fixed"]]
        if (
            len(rows) == 500
            and (sum(d["excluded"] for d in g), len(original))
            != {"geometry": (37, 82), "program": (32, 72)}[a]
        ):
            raise ValueError("Changed counts")
        for k in FAMILIES:
            scores.append(
                {
                    "method": a,
                    "family": k,
                    "n": len(g),
                    **{
                        f: sum(d[f] for d in g)
                        for f in ("rejected", "complete", "excluded")
                    },
                    **{
                        t: sum(state(d, k) == t for d in g)
                        for t in ("blocked", "uncertain", "possible")
                    },
                    "new": sum(
                        not d["excluded"] and any(e[k]["blocked"] for e in d["details"])
                        for d in g
                    ),
                }
            )
            for t in ("seam_equal", "ease", "gather"):
                edges = [e for e in original if e["role"] == t]
                seams.append(
                    {
                        "method": a,
                        "family": k,
                        "role": t,
                        "fixed": len(edges),
                        "blocked": sum(e[k]["blocked"] for e in edges),
                        "uncertain": sum(e[k]["uncertain"] for e in edges),
                        "shared": sum(e["same_vertex"] for e in edges),
                    }
                )
    decisions = []
    for k in FAMILIES:
        eligible = sum(any(r[a]["excluded"] for a in ARMS) for r in rows)
        passes = sum(any(state(r[a], k) == "possible" for a in ARMS) for r in rows)
        unresolved = sum(
            all(state(r[a], k) != "possible" for a in ARMS)
            and any(state(r[a], k) == "uncertain" for a in ARMS)
            for r in rows
        )
        decisions.append(
            {
                "family": k,
                "images": len(rows),
                "excluded": eligible,
                "possible": passes,
                "uncertain": unresolved,
                "advance": int(len(rows) == 500 and passes >= 5),
            }
        )
    return {
        "handle_designs.csv": scores,
        "handle_edges.csv": seams,
        "handle_decisions.csv": decisions,
    }


def run(validation, head, first, published):
    private(head)
    source = head / "seam_bounds"
    m, f = inputs(source, "all", "bound_free_seams")
    if any(digest(Path("sewable", k + ".py")) != v for k, v in m["modules"].items()):
        raise ValueError("Changed solver")
    _, text = predictions(validation)
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "source": digest(source / "all/done.json"),
        "validation": digest(validation / "graded.json"),
        "plan": digest(Path("docs/handle-reach.md")),
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "bound_free_seams",
                    "handle_reach",
                    "seam_reach",
                    "marginal_draw",
                    "paired_endpoint",
                )
            ),
        },
    }
    out = head / "handle_reach"
    rows = []
    for i in PILOT if first else range(1, 501):
        old = checked(source, f, i)
        rows.append(
            {
                "rank": i,
                "input": f[f"case_{i:03d}.json"],
                **{a: measure(old, a, text[a][i - 1]) for a in ARMS},
            }
        )
    data = tables(rows)
    if published:
        meta, idx = inputs(out, "all", Path(__file__).stem)
        if stamp != meta or any(
            checked(out, idx, r["rank"])
            != {**r, "source": digest(out / "protocol.json")}
            for r in rows
        ):
            raise ValueError("Different bounds")
        for name, t in data.items():
            if (
                render(t) != (out / "all" / name).read_bytes()
                or render(t) != (Path("reports") / name).read_bytes()
            ):
                raise ValueError("Different summary")
        print("Verified handle audit")
        return
    seal(out, stamp, rows, first, data)
    for t in data.values():
        print(render(t).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "head"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
