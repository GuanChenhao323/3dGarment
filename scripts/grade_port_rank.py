"""Score a frozen ranking against the archived independent candidate checks."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_port_components import FIELDS, PAPER, SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_port_rank import ARMS, FROZEN, METHODS, SPEC
from predict_stitch_program import digest
from seam_fragments import signature
from summarize_visual_mates import interval


def evaluate(r, g, p):
    ids = r["menus"]["sum"]
    details = g["details"]
    hits = [details[i]["incidence"] for i in ids]
    cap = g["scores"]["pool_sum"]
    if any(max(details[i][f] for i in ids) != cap[f] for f in FIELDS):
        raise ValueError("Wrong menu")
    out = {}
    choices = {
        "base": 0,
        "score": r["single"]["score"],
        **{k: p[k]["choice"] for k in METHODS},
    }
    for k, j in choices.items():
        z = details[j]
        miss = 1 - z["incidence"]
        lost = int(max(hits) and miss and j in ids)
        gap = 0.0
        if k in METHODS:
            rel = p[k]["relative"]
            if len(ids) != len(rel) or ids[int(np.argmax(rel))] != j or rel[0] != 0:
                raise ValueError("Different selection")
            if lost:
                gap = max(rel) - max(a for a, h in zip(rel, hits, strict=True) if h)
        out[k] = {
            **z,
            "switched": int(j != 0),
            "wrong_count": 1 - z["both"],
            "wrong_links": z["both"] - z["incidence"],
            "wrong_order": z["incidence"] - z["oriented"],
            "wrong_request": z["oriented"] - z["ordered"],
            "rescued": int(z["incidence"] and not hits[0]),
            "spoiled": int(miss and hits[0]),
            "gap": gap,
            "missed": lost,
            "missed_count": lost * (1 - z["both"]),
            "missed_links": lost * z["both"],
        }
    return out


def tables(rows, first):
    scores = []
    effects = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Denominator")
        if not g:
            continue
        for arm in ARMS:
            vals = [r["results"][arm] for r in g]
            for k in ("base", "score", *METHODS):
                header = {"support": tag, "arm": arm, "method": k, "n": len(g)}
                totals = {f: sum(v[k][f] for v in vals) for f in vals[0][k]}
                if totals["valid"] != len(g) or sum(
                    totals[f]
                    for f in (
                        "wrong_count",
                        "wrong_links",
                        "wrong_order",
                        "wrong_request",
                        "ordered",
                    )
                ) != len(g):
                    raise ValueError("Partial scores")
                gap = totals.pop("gap")
                totals["mean_gap_milli"] = (
                    round(1000 * gap / totals["missed"])
                    if k in METHODS and totals["missed"]
                    else -1
                )
                if k == "score":
                    for f in ("missed", "missed_count", "missed_links"):
                        totals[f] = -1
                scores.append(dict(**header, **totals))
                if first or k not in METHODS:
                    continue
                delta = np.array(
                    [[v[k][f] - v["base"][f] for f in PAPER] for v in vals]
                )
                groups = cluster([r["group"] for r in g], delta)
                for f, x, (mean, lo, hi), q in zip(
                    PAPER, delta.T, interval(delta), groups, strict=True
                ):
                    effects.append(
                        dict(
                            **header,
                            metric=f,
                            gain=int(sum(x > 0)),
                            loss=int(sum(x < 0)),
                            delta_ppm=mean,
                            lo_ppm=lo,
                            hi_ppm=hi,
                            groups=q["groups"],
                            group_lo=q["lo_ppm"],
                            group_hi=q["hi_ppm"],
                        )
                    )
    result = {"portrank_scores.csv": scores}
    if not first:
        result["portrank_effects.csv"] = effects
    return result


def run(root, first, published):
    private(root)
    sources = {
        "port_components": "draw_port_components",
        "port_component_grade": "grade_port_components",
        "port_rank_draw": "predict_port_rank",
    }
    src = {k: inputs(root / k, "all", v) for k, v in sources.items()}
    a, b, p = [v[0] for v in src.values()]
    if (
        not digest(root / "port_components/all/done.json")
        == p["origin"]
        == b["origin"][0]
        == FROZEN
        or not p["paired"] == a["paired"] == b["paired"]
        or p["spec"] != digest(SPEC)
        or p["fit"] != digest(root / "port_rank_fit/all/done.json")
    ):
        raise ValueError("Different cases")
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                *sources.values(),
                "cluster_plan_rules",
                "summarize_visual_mates",
                "marginal_draw",
            )
        ),
        "inputs": {k: digest(root / k / "all/done.json") for k in sources},
        "spec": p["spec"],
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        ids = [v[1][f"case_{i:03d}.json"] for v in src.values()]
        draw, grade, pred = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if not pred["input"] == ids[0] == grade["input"][0]:
            raise ValueError("Mismatched plans")
        results = {
            k: evaluate(draw["runs"][k], grade["results"][k], pred["runs"][k])
            for k in ARMS
        }
        rows.append(
            dict(
                rank=i,
                input=ids,
                results=results,
                **{k: grade[k] for k in ("group", "unseen", "novel")},
            )
        )
    out = root / "port_rank_grade"
    data = tables(rows, first)
    if not published:
        seal(out, meta, rows, first, data)
    part = "first" if first else "all"
    old, files = inputs(out, part, Path(__file__).stem)
    if meta != old or any(
        checked(out, files, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Changed case")
    for k, t in data.items():
        path = out / part / k
        if (
            render(t) != path.read_bytes()
            or published
            and path.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Different table")
        print(k, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
