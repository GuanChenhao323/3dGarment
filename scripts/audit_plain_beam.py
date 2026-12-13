"""Privileged recall of full matches in a frozen beam on unseen sewing graphs."""

import argparse
import json
from pathlib import Path

import networkx as nx
import torch
from beam_prefix import choices
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from draw_prefix_beam import render_choice, sources
from grade_port_stream import RULES, evaluate
from grade_stitch_vertex import sealed
from predict_pair_readout import heads
from predict_part_aux import helpers
from predict_receiver import load, solve
from predict_stitch_program import digest, read, record_json
from replay_part_plain import recompute, validate
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure
from train_pair_readout import backbone

LEVELS = (
    "paths",
    "count",
    "degrees",
    "wiring",
    "complete",
    "reference",
    "verified",
    "declared",
)


def wiring(data):
    g = nx.MultiGraph()
    g.add_edges_from((a[0], b[0]) for a, b, _ in data[1])
    return g


def structural(g, t):
    count = g.number_of_edges() == t.number_of_edges() > 0
    deg = count and sorted(d for _, d in g.degree()) == sorted(d for _, d in t.degree())
    return {
        "paths": 1,
        "count": int(count),
        "degrees": int(deg),
        "wiring": int(deg and nx.is_isomorphic(g, t)),
    }


def scores(row):
    return {
        "complete": row["raw"]["complete"],
        "reference": row["reference"],
        "verified": row["scores"]["independent"]["verified"],
        "declared": row["scores"]["declared"]["verified"],
    }


def coverage(beam, j, full):
    keys = LEVELS if full else LEVELS[:4]
    if (
        len(beam) > 8
        or (not beam) != (j is None)
        or (j is not None and not 0 <= j < len(beam))
    ):
        raise ValueError("Missing selection")
    for v in beam:
        seq = [v[k] for k in keys]
        if seq[:6] != sorted(seq[:6], reverse=True) or (full and max(seq[6:]) > seq[5]):
            raise ValueError("Invalid candidate coverage")
    return {
        m: {k: max((v[k] for v in h), default=0) for k in keys}
        for m, h in (("selected", [] if j is None else [beam[j]]), ("any", beam))
    }


def summary(rows):
    table = []
    for s, group in (
        ("total", rows),
        ("unseen", [r for r in rows if r["unseen"]]),
        ("new_order", [r for r in rows if r["novel"]]),
    ):
        if not group:
            continue
        for name, h in (
            ("all", group),
            ("other", [r for r in group if r["population"] == "other"]),
        ):
            if not h:
                continue
            for m in ("selected", "any"):
                for k in LEVELS if s != "total" else LEVELS[:4]:
                    table.append(
                        {
                            "n": len(group),
                            "support": s,
                            "subset": name,
                            "cases": len(h),
                            "method": m,
                            "metric": k,
                            "covered": sum(r[m][k] for r in h),
                        }
                    )
    return {"coverage.csv": table}


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    pred,
    paired,
    refs,
    top,
    draw,
    replay,
    out,
    first,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    layers, _ = load(fit, cfg, plain, relations, False)
    classifier = heads(relations, plain, cfg)
    pm = read(pred / "protocol.json")
    pf = sealed(pred, "all")
    tm, tf = inputs(top, "all", "score_part_aux")
    dm, df = inputs(draw, "all", "verify_part_aux")
    rm, rf = inputs(replay, "all", "replay_part_plain")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or pm["small"]
        or pm["helpers"] != helpers()
        or not cfg["paired"]
        == pm["paired"]
        == dm["paired"]
        == digest(paired / "paired.json")
        or not digest(pred / "protocol.json") == tm["pred"] == dm["pred"]
        or dm["fit"] != digest(fit / "done.json")
        or not tm["refs"] == rm["refs"] == digest(refs)
        or rm["sources"][0] != digest(draw / "all/done.json")
    ):
        raise ValueError("Changed input")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **rm["helpers"],
                **sources(),
                **signature(
                    (
                        "score_anonymous_beam",
                        "beam_prefix",
                        "grade_port_stream",
                        "replay_part_plain",
                        "predict_part_aux",
                    )
                ),
            },
            "refs": digest(refs),
            "archives": [
                digest(t / "all/done.json") for t in (pred, top, draw, replay)
            ],
            "privileged": "candidate coverage only",
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs), 1):
        f = out / f"case_{i:03d}.json"
        old = checked(replay, rf, i)
        t = checked(top, tf, i)
        v = checked(pred, pf, i)["plain"]
        if (
            t["input"] != pf[f.name]
            or checked(draw, df, i)["pred"] != pf[f.name]
            or old["unseen"] != t["unseen"]
            or (t["novel"] and not t["unseen"])
            or v["picks"] != choices(v["beam"])
        ):
            raise ValueError("Changed beam")
        if first and not t["unseen"]:
            continue
        j = v["picks"]["mean"]
        target = structure(json.loads(ref["geometry_text"]))
        g = wiring(target)
        cand = []
        details = {}
        truth = None
        for k, b in enumerate(v["beam"]):
            seq = b["actions"]
            graph = shape(seq)
            r = structural(wiring(graph), g)
            if t["unseen"]:
                r.update(dict.fromkeys(LEVELS[4:], 0))
                if k == j:
                    r.update(scores(old))
                elif r["wiring"]:
                    if truth is None:
                        truth = reference(ref)
                    e = render_choice(
                        net,
                        x[i - 1 : i],
                        classifier,
                        layers["independent"],
                        seq,
                        i,
                        1.1,
                    )
                    exact = int(contour_key(*graph) == contour_key(*target))
                    d = e["drawing"]
                    sol = solve(d, {"independent": e["rules"].get("independent", [])})[
                        "independent"
                    ]
                    z = {"drawing": d, "solutions": dict.fromkeys(RULES, sol)}
                    stats, proof = evaluate(ref, contour_key(*target), truth, z, exact)
                    e["solutions"] = {"independent": sol}
                    result = {
                        "entry": e,
                        "grade": stats["measured"],
                        "trace": proof["initial"],
                    }
                    r["complete"] = stats["raw"]["complete"]
                    if r["complete"]:
                        pack = {
                            "scores": {
                                "sum": {
                                    "raw": stats["raw"],
                                    "independent": stats["measured"],
                                }
                            },
                            "proof": {
                                "sum": {
                                    "initial": proof["initial"],
                                    "independent": proof["measured"],
                                }
                            },
                            "exact": {"sum": exact},
                        }
                        ans = recompute(ref, e, pack)
                        validate(ans, pack, {"family": old["population"]})
                        result["replay"] = ans
                        r.update(scores(ans))
                    details[str(k)] = result
            cand.append(r)
        levels = coverage(cand, j, t["unseen"])
        if old["raw"]["complete"] > levels["selected"]["wiring"] or (
            t["unseen"]
            and any(levels["selected"][k] != z for k, z in scores(old).items())
        ):
            raise ValueError("Baseline mismatch")
        row = {
            "source": stamp,
            "rank": i,
            "unseen": t["unseen"],
            "novel": t["novel"],
            "population": old["population"],
            "pred": pf[f.name],
            "replay": rf[f.name],
            "pick": j,
            "candidates": cand,
            **levels,
        }
        record_json(f, json.loads(json.dumps({**row, "details": details})))
        rows.append(row)
        files[f.name] = digest(f)
        if first and len(rows) == 8:
            break
        if i % 100 == 0:
            print(i, flush=True)
    if len(rows) != (8 if first else 500) or (
        not first
        and (sum(r["unseen"] for r in rows), sum(r["novel"] for r in rows)) != (111, 62)
    ):
        raise ValueError("Changed population")
    finish(out, "first" if first else "all", files, summary(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "pred",
        "paired",
        "refs",
        "top",
        "draw",
        "replay",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
