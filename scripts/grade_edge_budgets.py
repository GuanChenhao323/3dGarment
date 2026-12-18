"""Evaluate sealed graph choices and test the readout on matching local panel options."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from boundary_bundles import encode
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_conditional_links import tally
from grade_typed_links import CONTRAST, METRICS, SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from probe_mate_length import curve
from rank_edge_budgets import BUDGET, METHODS, SPEC
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval

from sewable.gen.train import target_of

PROFILE = "f626729be7e54aad9af039e66b3d183f8b29d2eaa5b7b66146a3e5b292d1a59c"
SEAL = "f14bb8103e48a42df558cedbc7fd504863a2d798b4207751107cda8fd0d25c24"
VARIANTS = ("image", "mean", "shift")
POLICIES = (*METHODS, "union")


def frequency(paired):
    file = paired / "geometry.train.jsonl"
    if digest(file) != read(paired / "paired.json")["train"]["geometry"]["sha256"]:
        raise ValueError("Training data changed")
    counts = Counter()
    for r in records(file):
        if r["split"] != "train":
            raise ValueError("Wrong split")
        for key, t in encode(json.loads(target_of(r))).items():
            if len(key) == 1 and any(t):
                counts[key[0], t] += 1
    if len(counts) != 862 or sum(v == 1 for v in counts.values()) != 90:
        raise ValueError("Wrong options")
    return counts


def error(panel, item):
    mask = item["mask"]
    actual = np.asarray([curve(panel, i).length() for i, x in enumerate(mask) if x])[
        :, None
    ]
    pred = np.asarray(item["lengths"])
    if (
        not len(actual)
        or pred.shape != (len(actual), 3)
        or np.any(pred <= 0)
        or not np.isfinite(pred).all()
    ):
        raise ValueError("Invalid prediction")
    return {
        "edges": len(actual),
        "error": np.abs(pred - actual).sum(0).tolist(),
        "log_error": np.abs(np.log(pred) - np.log(actual.clip(min=0.1)))
        .sum(0)
        .tolist(),
    }


def evaluate(row, old, ref, frequency):
    obj = json.loads(ref["geometry_text"])
    target = structure(obj)
    candidates = row["candidates"]
    base = candidates[0]
    scores = []
    for plan in candidates:
        raw = tally(plan, target, base["actions"])
        scores.append({k: raw[k] for k in METRICS})
    if any(
        scores[0][k] != old["scores"]["joint"][k] for k in ("valid", "both", *CONTRAST)
    ):
        raise ValueError("First choice changed")
    selected = {m: scores[j] for m, j in row["pick"].items()}
    selected["union"] = {k: max(t[k] for t in scores) for k in METRICS}
    # Reference rows carry extra instruction fields after the flip bit.
    masks = encode({"panels": obj["panels"], "stitches": target[1]})
    panels = {v["name"]: v for v in obj["panels"]}
    audit = []
    for name, item in base["budgets"].items():
        mask = tuple(item["mask"])
        if mask != masks.get((name,)):
            continue
        count = frequency[name, mask]
        if not count:
            raise ValueError("Unknown panel")
        audit.append({"freq": count, **error(panels[name], item)})
    # Relative to the first plan, does the length term favor an accurate graph?
    margins = {}
    for m in METHODS[1:]:
        vals = [
            t["costs"][m] - (0 if m == "length_only" else t["fine"]) for t in candidates
        ]
        good = [vals[j] for j, s in enumerate(scores) if s["incidence"]]
        bad = [vals[j] for j, s in enumerate(scores) if not s["incidence"]]
        if good and bad:
            delta = min(bad) - min(good)
            margins[m] = 1 if delta > 1e-8 else -1 if delta < -1e-8 else 0
    return {
        "scores": selected,
        "pick": row["pick"],
        "size": len(candidates),
        "stop": row["stop"],
        "local": audit,
        "panels": len(base["budgets"]),
        "contrast": margins,
        "candidates": scores,
        **{k: old[k] for k in ("unseen", "novel", "group")},
    }


def decision(counts):
    def difference(s, m, k):
        return counts[s, "declared"][k] - counts[s, m][k]

    joint = difference("all", "joint", "incidence")
    measured = difference("all", "measured", "incidence")
    new = difference("novel", "joint", "incidence")
    other = difference("novel", "measured", "incidence")
    exact = difference("all", "joint", "exact")
    overall = joint >= 5 and measured >= 3 and new >= 0 and exact >= 0
    novel = new >= 3 and other >= 3 and joint >= 0 and exact >= -2
    return {
        "vs_joint": joint,
        "vs_measured": measured,
        "new_vs_joint": new,
        "new_vs_measured": other,
        "exact_vs_joint": exact,
        "overall": int(overall),
        "novel": int(novel),
        "draw": int(overall or novel),
    }


def tables(rows):
    counts = {}
    pairs = []
    local = []
    margin = []
    for support, n in SUPPORT.items():
        g = [r for r in rows if support == "all" or r[support]]
        if len(g) != n:
            raise ValueError("Denominator changed")
        for m in POLICIES:
            counts[support, m] = dict(
                support=support,
                method=m,
                n=n,
                **{k: sum(r["scores"][m][k] for r in g) for k in METRICS},
            )
        controls = [m for m in METHODS if m != "declared"]
        delta = np.array(
            [
                [
                    r["scores"]["declared"][k] - r["scores"][m][k]
                    for m in controls
                    for k in CONTRAST
                ]
                for r in g
            ]
        )
        by_group = cluster([r["group"] for r in g], delta)
        spec = [(m, k) for m in controls for k in CONTRAST]
        for (m, k), col, (d, lo, hi), t in zip(
            spec, delta.T, interval(delta), by_group, strict=True
        ):
            if d != t["delta_ppm"]:
                raise ValueError("Different estimator")
            pairs.append(
                {
                    "support": support,
                    "control": m,
                    "metric": k,
                    "n": n,
                    "changed": sum(r["pick"]["declared"] != r["pick"][m] for r in g),
                    "gain": int((col > 0).sum()),
                    "loss": int((col < 0).sum()),
                    "delta_ppm": int(d),
                    "lo_ppm": int(lo),
                    "hi_ppm": int(hi),
                    "groups": t["groups"],
                    "graph_lo": t["lo_ppm"],
                    "graph_hi": t["hi_ppm"],
                }
            )
        for m in METHODS[1:]:
            xs = [r["contrast"][m] for r in g if m in r["contrast"]]
            margin.append(
                {
                    "support": support,
                    "method": m,
                    "n": len(xs),
                    "favors": xs.count(1),
                    "opposes": xs.count(-1),
                    "tie": xs.count(0),
                }
            )
        for tag in ("all", "repeated", "single"):
            parts = [
                [
                    v
                    for v in r["local"]
                    if tag == "all" or (v["freq"] > 1) == (tag == "repeated")
                ]
                for r in g
            ]
            subset = [v for vs in parts for v in vs]
            if not subset:
                continue
            size = sum(v["edges"] for v in subset)
            for j, label in enumerate(VARIANTS):
                local.append(
                    {
                        "support": support,
                        "group": tag,
                        "feature": label,
                        "designs": sum(bool(x) for x in parts),
                        "offered": sum(r["panels"] for r in g),
                        "panels": len(subset),
                        "edges": size,
                        "mae_um": round(
                            1000 * sum(v["error"][j] for v in subset) / size
                        ),
                        "log_mae_ppm": round(
                            1e6 * sum(v["log_error"][j] for v in subset) / size
                        ),
                    }
                )
    stats = dict(
        n=len(rows),
        total=sum(r["size"] for r in rows),
        short=sum(r["size"] < 4 for r in rows),
        limits=sum(r["stop"] == "node_limit" for r in rows),
        **decision(counts),
    )
    return {
        "budget_scores.csv": list(counts.values()),
        "budget_pairs.csv": pairs,
        "budget_decision.csv": [stats],
        "budget_local.csv": local,
        "budget_margins.csv": margin,
    }


def run(root, paired, refs, first, published):
    private(root)
    p = root / "edge_budget_plans"
    q = root / "profile_grade"
    out = root / "edge_budget_grade"
    a, af = inputs(p, "all", "rank_edge_budgets")
    b, bf = inputs(q, "all", "grade_profile")
    if not (
        digest(p / "all/done.json") == SEAL
        and digest(q / "all/done.json") == PROFILE
        and a["inputs"][2] == BUDGET
        and digest(SPEC) == a["spec"]
        and a["paired"] == digest(paired / "paired.json")
        and a["seam"] == digest(Path("sewable/check/seamline.py"))
    ):
        raise ValueError("Wrong study")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **a["helpers"],
            **b["helpers"],
            **signature(
                (
                    "grade_profile",
                    "rank_edge_budgets",
                    "grade_typed_links",
                    "cluster_plan_rules",
                    "grade_conditional_links",
                    "score_coupled_images",
                    "stitch_topology",
                    "summarize_visual_mates",
                    "check_plan_evidence",
                    "probe_mate_length",
                )
            ),
        },
        "plans": SEAL,
        "old": PROFILE,
        "refs": digest(refs),
    }
    if published:
        before, idx = inputs(out, "all", Path(__file__).stem)
        if before != meta:
            raise ValueError("Stale grades")
    freq = frequency(paired)
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        plan = checked(p, af, i)
        old = checked(q, bf, i)
        r = {
            "rank": i,
            "input": [af[name], bf[name]],
            **evaluate(plan, old, truth[i - 1], freq),
        }
        if published and checked(out, idx, i) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Different reference check")
        rows.append(r)
    t = {} if first else tables(rows)
    if published:
        for k, v in t.items():
            if (
                not render(v)
                == (Path("reports") / k).read_bytes()
                == (out / "all" / k).read_bytes()
            ):
                raise ValueError("Report mismatch")
        print("Verified all candidate rankings and local error tables")
        return
    seal(out, meta, rows, first, t)
    for k in t:
        print(k, digest(out / "all" / k))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
