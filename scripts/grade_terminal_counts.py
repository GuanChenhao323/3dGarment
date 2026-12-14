"""Verify terminal reranking and measure semantic recovery on every verified garment."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_contact_counts import changed
from grade_count_reserve import METHODS
from predict_stitch_program import digest, read, record_json
from score_contact_counts import joined, sources
from score_rule_recovery import expected, score
from score_stitch_program import reference
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand

STAGES = ("original", "terminal", "guided")


def gated(drawing, grade, arm, truth):
    result = {}
    e = drawing["entry"]
    for m in METHODS:
        z = arm["methods"][m]
        if not z["verified"]:
            result[m] = 0
            continue
        owner = "free" if m in ("post", "fixed") else e["owners"][m]
        g = e["drafts"][owner]["geometry"]
        ops = expand(g, e["rules"]["equal" if m in ("post", "equal") else "learned"])
        info = grade["proof"][owner]["initial"]["correspondence"]
        match = score(truth, g["stitches"], ops, info)["all"]
        if not match["complete"]:
            raise ValueError("Verified with missing seam")
        result[m] = match["full_rule"]
    return result


def evaluate(i, job, old, t, choice, stamp, h):
    d, g, p, ref = job
    a, b = old["original"], old["guided"]
    owner = t["owner"]
    prev = old.get("proof") or g
    trace = None
    if owner == "terminal":
        _, c, trace = changed((i, t, ref, g["support"], stamp, h))
    elif owner in ("guided", "original"):
        c = old[owner]
    else:
        raise ValueError("Wrong owner")

    def selected(draw):
        return (
            draw["beam"][draw["pick"]]["actions"] if draw["pick"] is not None else None
        )

    if (selected(d) == selected(t)) != (owner == "original") or (
        selected(t) == selected(p)
    ) != bool(choice["result"]["same"]["terminal_both"]):
        raise ValueError("Unexpected reuse")
    if owner == "guided" and selected(t) != selected(p):
        raise ValueError("Incorrect drawing")
    views = {"original": a, "terminal": c, "guided": b}
    for k, z in views.items():
        structural = choice["result"][
            {"original": "base", "terminal": "terminal", "guided": "both"}[k]
        ]
        if z["levels"]["drawn"] and any(
            z["levels"][key] != structural[key]
            for key in ("signed", "unsigned", "count", "graph")
        ):
            raise ValueError("Selection mismatch")
    need = any(v["verified"] for z in views.values() for v in z["methods"].values())
    truth = expected(*reference(ref)) if need else None
    hits = {"original": gated(d, g, a, truth)}
    hits["guided"] = gated(p, prev, b, truth) if p["changed"] else hits["original"]
    hits["terminal"] = gated(t, trace, c, truth) if trace else hits[owner]
    methods = {}
    for k, z in views.items():
        methods[k] = {
            m: dict(**v, joint=hits[k][m], self_joint=hits[k][m] * v["self"])
            for m, v in z["methods"].items()
        }
    return {
        "rank": i,
        "source": stamp,
        "support": g["support"],
        "gathers": g["gathers"],
        "methods": methods,
        "owner": owner,
        "proof": trace,
    }


def tables(rows):
    scores = []
    pairs = []
    for tag in ("all", "seen", "unseen", "none", "modal", "other"):
        group = [r for r in rows if tag in ("all", r["support"], r["gathers"])]
        if not group:
            continue
        n = len(group)
        for m in METHODS:
            for arm in STAGES:
                v = [r["methods"][arm][m] for r in group]
                sums = {k: sum(z[k] for z in v) for k in v[0]}
                for k in ("iou_ppm", "f1_ppm"):
                    sums[k] = round(sums[k] / n)
                scores.append(dict(support=tag, stage=arm, method=m, n=n, **sums))
            for a, b in (
                ("original", "terminal"),
                ("original", "guided"),
                ("terminal", "guided"),
            ):
                for k in ("verified", "joint", "self_joint", "t2", "complete"):
                    delta = [
                        r["methods"][b][m][k] - r["methods"][a][m][k] for r in group
                    ]
                    pairs.append(
                        {
                            "support": tag,
                            "method": m,
                            "control": a,
                            "stage": b,
                            "metric": k,
                            "n": n,
                            "gain": delta.count(1),
                            "loss": delta.count(-1),
                        }
                    )
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(paired, refs, draw, grade, proposal, graded, split, terminal, out, first):
    roots, files, hashes, cases = sources(paired, refs, draw, grade, proposal, out)
    gm, gf = inputs(graded, "all", "grade_contact_counts")
    sm, sf = inputs(split, "all", "separate_count_guidance")
    tm, tf = inputs(terminal, "all", "draw_terminal_counts")
    if not (
        gm["sources"] == sm["sources"] == hashes
        and gm["struct"] == sm["struct"]
        and tm["baseline"] == hashes[0]
        and tm["draw"] == hashes[2]
    ):
        raise ValueError("Changed archives")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": hashes
            + [digest(f / "all/done.json") for f in (graded, split, terminal)],
            "helpers": signature(
                (
                    "grade_contact_counts",
                    "grade_count_reserve",
                    "score_rule_recovery",
                    "grade_role_amount",
                    "score_stitch_program",
                    "score_contact_counts",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else read(out / "first/done.json")
    result = {}
    rows = []
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        if pilot and i <= 120:
            row = checked(out, pilot["files"], i)
        else:
            job = joined(i, roots, files, cases)
            t = checked(terminal, tf, i)
            if t["baseline"] != files[0][name]:
                raise ValueError("Wrong drawing")
            row = evaluate(
                i,
                job,
                checked(graded, gf, i),
                t,
                checked(split, sf, i),
                stamp,
                tf[name],
            )
            record_json(out / name, json.loads(compact(row)))
        rows.append(row)
        result[name] = digest(out / name)
        if i % 40 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", result, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired",
        "refs",
        "draw",
        "grade",
        "proposal",
        "graded",
        "split",
        "terminal",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
