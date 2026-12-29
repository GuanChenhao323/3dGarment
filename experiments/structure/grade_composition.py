"""Audit generated plans and distinguish composition from synthetic graph exposure."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import networkx as nx
from boundary_bundles import encode
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from experiments.structure import grade_height_routing as baseline
from experiments.structure import predict_composition as pred

old = pred.old
STUDY = "composition_grade"
PRIOR = "b2fbdc4f3a93795b56bc64eeedcfd40e244beb21aa37e10abcf151eaa4830a0f"
ARMS = (*pred.train.ARMS, "height")


def reference_layout(obj):
    # Reference records can append construction labels to each stitch.
    # Only incidence is used to identify a training exposure.
    return encode({**obj, "stitches": [s[:3] for s in obj["stitches"]]})


def graph(s):
    g = nx.Graph()
    for k, n in json.loads(s):
        if len(k) == 1:
            g.add_node(k[0])
        else:
            g.add_edge(*k, n=n)
    key = tuple(
        sorted((g.degree(x, weight="n"), g[x][x]["n"] if x in g[x] else 0) for x in g)
    )
    return key, g


class Exposure:
    def __init__(self, variants):
        self.catalog = set(variants)
        self.buckets = defaultdict(list)
        for v in sorted(self.catalog):
            key, g = graph(v)
            self.buckets[key].append(g)

    def test(self, s):
        if s in self.catalog:
            return "named"
        key, g = graph(s)
        if any(
            nx.is_isomorphic(
                g, h, edge_match=nx.algorithms.isomorphism.numerical_edge_match("n", 0)
            )
            for h in self.buckets[key]
        ):
            return "renamed"
        return "absent"


def evaluate(items, sig, ref, exposure):
    current, height, prior = items
    if (
        current["input"] != sig[1]
        or prior["input"][0] != sig[1]
        or set(current["plans"]) != set(pred.train.ARMS)
    ):
        raise ValueError("Different baseline")
    target = old.structure(json.loads(ref["geometry_text"]))
    truth = baseline.expected(*baseline.reference(ref))
    results = {"height": baseline.grade(height["plans"]["height"], target, truth)}
    if results["height"] != prior["outputs"]["height"]:
        raise ValueError("Height score drift")
    for k, p in current["plans"].items():
        lookup = k == "marginal"
        if p["reader"] != ("mode" if lookup else "typed") or (
            lookup and p.get("operations") != p.get("mode")
        ):
            raise ValueError("Nonmodal hidden labels")
        results[k] = baseline.grade(p, target, truth)
    source = exposure.test(
        pred.train.mix.named(reference_layout(json.loads(ref["geometry_text"])))
    )
    return {
        "outputs": results,
        "source_graph": source,
        **{k: prior[k] for k in ("unseen", "novel", "group")},
    }


def decision(t):
    a, h = t["all", "aligned"], t["all", "height"]
    n = t["novel", "aligned"]["oriented"]
    flags = {
        "novel": int(n >= 3 + t["novel", "height"]["oriented"]),
        "static": int(n > t["novel", "static"]["oriented"]),
        "orders": int(a["oriented"] >= h["oriented"] - 5),
        "programs": int(a["named"] >= h["named"] - 2),
        "marginal": int(a["named"] >= t["all", "marginal"]["named"]),
    }
    return {**flags, "advance": int(all(flags.values()))}


def partition(rows):
    output = []
    for name in ("all", "unseen", "novel"):
        for tag in ("named", "renamed", "absent"):
            part = [
                r
                for r in rows
                if r["source_graph"] == tag and (name == "all" or r[name])
            ]
            for arm in ARMS:
                output.append(
                    {
                        "group": name,
                        "exposure": tag,
                        "arm": arm,
                        "n": len(part),
                        **{
                            k: sum(r["outputs"][arm][k] for r in part)
                            for k in (
                                "valid",
                                "both",
                                "incidence",
                                "oriented",
                                "exact",
                                "complete",
                                "named",
                            )
                        },
                    }
                )
    return output


def tables(rows):
    totals = {}
    pairs = []
    for g, n in baseline.SUPPORT.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Changed population")
        for k in ARMS:
            results = [r["outputs"][k] for r in seq]
            totals[g, k] = {
                "group": g,
                "arm": k,
                "n": n,
                **{m: sum(row[m] for row in results) for m in results[0]},
            }
        keys = [
            (k, m)
            for k in ARMS[1:]
            for m in ("stitches", "both", *baseline.COMPARE, "mode_named")
        ]
        delta = [
            [r["outputs"]["aligned"][m] - r["outputs"][k][m] for k, m in keys]
            for r in seq
        ]
        for (k, m), v, s in zip(
            keys,
            zip(*delta, strict=True),
            cluster([r["group"] for r in seq], delta),
            strict=True,
        ):
            pairs.append(
                {
                    "group": g,
                    "control": k,
                    "metric": m,
                    "gain": v.count(1),
                    "loss": v.count(-1),
                    "groups": s["groups"],
                    "delta": s["delta_ppm"],
                    "lo": s["lo_ppm"],
                    "hi": s["hi_ppm"],
                }
            )
    return {
        "composition_scores.csv": list(totals.values()),
        "composition_pairs.csv": pairs,
        "composition_gate.csv": [decision(totals)],
        "composition_exposure.csv": partition(rows),
    }


def run(root, paired, refs, archive, published):
    old.private(root)
    src = read(root / pred.STUDY / "protocol.json")
    past = read(root / baseline.STUDY / "protocol.json")
    if (
        src["spec"] != digest(pred.train.SPEC)
        or src["code"] != digest(Path(pred.__file__))
        or src["height"] != pred.HEIGHT
        or past["paired"] != src["paired"]
        or src["paired"] != digest(paired / "paired.json")
        or past["refs"] != digest(refs)
    ):
        raise ValueError("Changed protocol")
    fit = root / pred.train.STUDY / "all"
    if (
        digest(fit / "done.json") != src["fit"]
        or digest(fit / "schedule.json") != read(fit / "done.json")["schedule"]
    ):
        raise ValueError("Training exposure drift")
    exposure = Exposure(read(fit / "schedule.json")["graphs"])
    parents = {pred.STUDY: archive, pred.base.STUDY: pred.HEIGHT, baseline.STUDY: PRIOR}
    arc = [(root / k, old.bind(root / k, h)) for k, h in parents.items()]
    tag = {
        "code": digest(Path(__file__)),
        "spec": src["spec"],
        "training": src["fit"],
        "networkx": nx.__version__,
        "archives": parents,
        "refs": past["refs"],
        "paired": src["paired"],
        "modules": [
            digest(Path(m.__file__)) for m in (pred, old, baseline, pred.base.archive)
        ],
        "helpers": signature(
            (
                "cluster_plan_rules",
                "grade_typed_links",
                "grade_conditional_links",
                "score_coupled_images",
                "score_stitch_program",
                "score_rule_recovery",
                "stitch_topology",
                "score_prefix_beam",
                "audit_sewn_order",
            )
        ),
    }
    if tag["helpers"] != past["helpers"]:
        raise ValueError("Changed grading helpers")
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", tag)
    if read(out / "protocol.json") != tag:
        raise ValueError("Wrong sources")
    rows = []
    for i, ref in enumerate(old.cohort(paired, refs), 1):
        sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
        items = [old.checked(p, idx, i) for p, idx in arc]
        rows.append({"rank": i, "input": sig, **evaluate(items, sig, ref, exposure)})
        if i == 8:
            pred.base.archive.save(out, "first", rows, published)
        if i % 50 == 0:
            print(i, flush=True)
    pred.base.archive.save(out, "all", rows, published, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
