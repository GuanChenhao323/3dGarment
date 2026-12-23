"""Score anonymous output kernels on fixed candidate assemblies."""

import argparse
import json
from pathlib import Path

import torch
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort

from experiments.structure import grade_assemble_late as prev
from experiments.structure import port_neighborhood as src
from sewable.gen.stitch_program import compact

base = src.base
g = prev.g
selected = prev.selected
STUDY = src.STUDY + "_grade"
PRED = "93226bd1446d7f88a73a69bcb0503faf6839b9935e89ce39306910a7d251c0c2"
PRIOR = "48dff9aa6477a35542416a72708b158d742f6596abd13a7dfafe5fdcf914d706"


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "parent": src.protocol(features, paired),
        "reference": prev.protocol(features, paired, refs),
        "inputs": [PRED, PRIOR],
    }


def contrast(winner, old, first, hits, scores):
    eligible = any(hits) and not hits[old]
    if scores[winner] != max(scores):
        raise ValueError("Not maximum")
    favorable = tied = lower = 0
    if eligible:
        diff = max(s for s, h in zip(scores, hits, strict=True) if h) - scores[old]
        favorable, tied, lower = int(diff > 0), int(diff == 0), int(diff < 0)
    z = int(hits[winner])
    return {
        "graph": z,
        "gain": z * (1 - hits[old]),
        "lost": (1 - z) * hits[old],
        "gain_original": z * (1 - first),
        "lost_original": (1 - z) * first,
        "misses": int(eligible),
        "better": favorable,
        "equal": tied,
        "worse": lower,
        "better_missed": favorable * (1 - z),
    }


def rows(features, root, paired, refs, ids):
    new = g.sp.verify(root / src.STUDY, PRED)
    old = g.sp.verify(root / src.src.STUDY, src.PRIOR)
    baseline = g.sp.verify(root / prev.STUDY, PRIOR)
    bound = g.sp.verify(root / prev.prev.STUDY, prev.PRIOR)
    if read(new[0] / "protocol.json") != src.protocol(features, paired) or read(
        baseline[0] / "protocol.json"
    ) != prev.protocol(features, paired, refs):
        raise ValueError("Protocol drift")
    truth = cohort(paired, refs)
    for i in ids:
        f = f"case_{i:03d}.json"
        a, b, c, d = [checked(*v, i) for v in (new, old, baseline, bound)]
        if a["input"] != old[1][f] or c["input"] != [old[1][f], bound[1][f]]:
            raise ValueError("Parent drift")
        cat = selected.Catalog()
        target = cat.index(
            selected.old.structure(json.loads(truth[i - 1]["geometry_text"]))
        )
        items = a["items"]
        j = a["old"]
        controls = b["selected"]["named"]
        if items[j]["plan"] != controls["defer"]["plan"]:
            raise ValueError("Old winner changed")
        first = cat.index(selected.layout.layout(controls["control"]["plan"]))
        keys = [cat.index(selected.layout.layout(t["plan"])) for t in items]
        hits = [int(k[0] == target[0]) for k in keys]
        old_truth = c["scores"]["named"]
        reachable = d["scores"]["typed"]["named"]["unsigned"]
        if not a["cap"] and max(hits) != reachable:
            raise ValueError("Different graph support")
        if (
            hits[j],
            int(keys[j] == target),
            int(first[0] == target[0]),
            int(first == target),
        ) != tuple(
            old_truth[k] for k in ("graph", "contour", "base_graph", "base_contour")
        ):
            raise ValueError("Old controls drift")
        scores = {}
        for m in src.ARMS:
            k = a["picked"][m]
            values = [v["scores"][m] for v in items]
            scores[m] = {
                **contrast(k, j, old_truth["base_graph"], hits, values),
                "contour": int(keys[k] == target),
                "contour_gain": int(keys[k] == target and keys[j] != target),
                "contour_loss": int(keys[k] != target and keys[j] == target),
                "contour_gain_original": int(keys[k] == target and first != target),
                "contour_loss_original": int(keys[k] != target and first == target),
                "changed": int(keys[k][0] != keys[j][0]),
                "graphs": len({t[0] for t in keys}),
                "available": max(hits),
                "cap": a["cap"],
                "old": hits[j],
                "old_contour": int(keys[j] == target),
            }
        yield {
            "rank": i,
            "input": [new[1][f], baseline[1][f]],
            "scores": scores,
            "novel": c["novel"],
            "unseen": c["unseen"],
        }


def gate(v, u, shift):
    return int(
        u["graph"] >= u["old"] + 2
        and u["graph"] > shift["graph"]
        and v["graph"] >= v["old"]
        and v["contour"] >= v["old_contour"]
    )


def tables(result):
    out = []
    paired = []
    for tag, n in g.TAGS.items():
        part = [r for r in result if tag == "all" or r[tag]]
        if len(part) != n:
            raise ValueError("Wrong denominator")
        for m in src.ARMS:
            v = [r["scores"][m] for r in part]
            out.append(
                {
                    "support": tag,
                    "method": m,
                    "n": n,
                    **{j: sum(t[j] for t in v) for j in v[0]},
                }
            )
        for m in ("star", "shift"):
            for k in ("graph", "contour", "better"):
                delta = [
                    r["scores"]["neighborhood"][k] - r["scores"][m][k] for r in part
                ]
                paired.append(
                    {
                        "support": tag,
                        "n": n,
                        "vs": m,
                        "metric": k,
                        "gain": delta.count(1),
                        "loss": delta.count(-1),
                        "net": sum(delta),
                    }
                )
    lut = {(r["support"], r["method"]): r for r in out}
    passed = gate(
        lut["all", "neighborhood"], lut["novel", "neighborhood"], lut["novel", "shift"]
    )
    return {
        "port_neighborhood.csv": out,
        "port_neighborhood_pairs.csv": paired,
        "port_neighborhood_gate.csv": [{"advance": passed}],
    }


def run(features, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired, refs)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    result = []
    files = {}
    for i, r in zip(ids, rows(features, root, paired, refs, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        result.append(r)
        if i % 50 == 0:
            print(i, flush=True)
    if not any(r["scores"] for r in result):
        raise ValueError("No parent")
    reports = {} if first else tables(result)
    if not published:
        finish(out, part, files, reports)
    for name, table in reports.items():
        if render(table) != (out / part / name).read_bytes() or (
            published and render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Report drift")
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
