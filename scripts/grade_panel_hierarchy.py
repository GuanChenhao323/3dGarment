"""Compare autonomous structures and the local panel decisions behind them."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_crossing_support import reference
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from factor_crossings import SOURCE, menu
from grade_crossing_factors import PRIOR
from grade_typed_links import METRICS
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from plan_panel_hierarchy import METHODS
from predict_stitch_program import digest
from probe_panel_occupancy import label
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_prefix_beam import compare
from seam_fragments import signature
from train_panel_hierarchy import SPEC

TYPES = ("size", "degree", "counts", "mask")
FIELDS = (
    "incidence",
    "oriented",
    "exact",
    "presence",
    "degree",
    "counts",
    "mask",
    "local_degree",
    "local_counts",
    "local_mask",
)
SUBSETS = {"all": 500, "unseen": 111, "novel": 42}


def mode(opts, z, t):
    masses = {}
    for m, s in zip(opts[1:], z[1:], strict=True):
        k = label(m, t)
        masses[k] = np.logaddexp(masses.get(k, -np.inf), s)
    return max(masses, key=masses.get)


def score(d, z, p, target, v):
    fine, broad = d.costs(z)
    ok = "actions" in p
    if ok:
        ids = d.offsets[:-1] + np.array(p["picks"])
        r = d.unpack(ids, fine, broad)
        if (
            r["actions"] != p["actions"]
            or p["mismatch"]
            or abs(p["regret"] - r["fine"]) > 1e-5
        ):
            raise ValueError("Stale plan")
    raw = compare(shape(p["actions"]) if ok else None, target)
    out = {k: raw[k] for k in METRICS}
    desired = {key: value for key, value in v.items() if len(key) == 1}
    selected = {}
    local = {t: {} for t in TYPES}
    for i in np.flatnonzero(d.panels):
        k = d.keys[i]
        opts = d.vocab[i]
        if ok and (m := opts[p["picks"][i]]):
            selected[k] = m
        if k in desired:
            a, b = d.offsets[i : i + 2]
            for t in TYPES:
                local[t][k] = mode(opts, z[a:b], t)
    out["presence"] = int(ok and selected.keys() == desired.keys())
    for t in TYPES:
        req = {k: label(x, t) for k, x in desired.items()}
        out[t] = int(ok and req == {k: label(x, t) for k, x in selected.items()})
        out["local_" + t] = int(req == local[t])
    if not (
        out["mask"] <= out["counts"] <= min(out["size"], out["degree"])
        and max(out["size"], out["degree"]) <= out["presence"]
        and out["degree"] <= out["both"]
    ):
        raise ValueError("Inconsistent recovery")
    return out


def decisions(scores, pairs):
    def get(tag, k, field):
        return next(
            t[field] for t in scores if t["method"] == k and t["support"] == tag
        )

    out = []
    for k in ("degree", "size"):

        def lead(tag, field, k=k):
            return get(tag, k, field) - max(
                get(tag, c, field) for c in ("flat", "random")
            )

        novel = lead("novel", "incidence")
        floors = {f: lead("all", f) for f in FIELDS[:3]}
        lo = [
            t["lo_ppm"]
            for t in pairs
            if t["method"] == k
            and t["support"] == "all"
            and t["metric"] == "incidence"
            and t["control"] in ("flat", "random")
        ]
        if len(lo) != 2:
            raise ValueError("Missing contrast")
        out.append(
            {
                "method": k,
                "novel": novel,
                **floors,
                "draw": int(novel >= 3 and min(floors.values()) >= 0),
                "positive": int(min(lo) > 0),
            }
        )
    return out


def pipeline(seq, m, c, t):
    # Track cases that switched the entire local prediction, including panel absences after solving.
    rows = []
    for kind, a, b in (("gain", m, c), ("loss", c, m)):
        vals = [
            r["scores"][a]
            for r in seq
            if r["scores"][a]["local_" + t] and not r["scores"][b]["local_" + t]
        ]
        rows.append(
            {
                "method": m,
                "control": c,
                "field": t,
                "change": kind,
                "n": len(vals),
                "failed": sum(1 - z["valid"] for z in vals),
                "roster": sum(z["valid"] - z["presence"] for z in vals),
                "changed": sum(z["presence"] - z[t] for z in vals),
                "wrong_graph": sum(z[t] * (1 - z["incidence"]) for z in vals),
                "retained_graph": sum(z[t] * z["incidence"] for z in vals),
            }
        )
    return rows


def tables(rows):
    scores = []
    pairs = []
    flow = []
    for tag, n in SUBSETS.items():
        seq = [r for r in rows if tag in r["tags"]]
        if len(seq) != n:
            raise ValueError("Changed subset")
        for k in METHODS:
            stats = [r["scores"][k] for r in seq]
            scores.append(
                {
                    "support": tag,
                    "method": k,
                    "n": n,
                    **{m: sum(s[m] for s in stats) for m in stats[0]},
                }
            )
        keys = [
            (m, c, k)
            for m, c in (
                ("degree", "flat"),
                ("degree", "random"),
                ("degree", "size"),
                ("size", "flat"),
                ("size", "random"),
            )
            for k in FIELDS
        ]
        delta = np.array(
            [[r["scores"][m][k] - r["scores"][c][k] for m, c, k in keys] for r in seq]
        )
        for (m, c, k), v, s in zip(
            keys, delta.T, cluster([r["group"] for r in seq], delta), strict=True
        ):
            if tag == "all" and s["groups"] != 325:
                raise ValueError("Group drift")
            pairs.append(
                {
                    "support": tag,
                    "method": m,
                    "control": c,
                    "metric": k,
                    "gain": int((v > 0).sum()),
                    "loss": int((v < 0).sum()),
                    **s,
                }
            )
        for m in ("degree", "size"):
            for c in ("flat", "random"):
                for t in ("degree", "counts"):
                    flow.extend({"support": tag, **r} for r in pipeline(seq, m, c, t))
    return {
        "panel_tree_scores.csv": scores,
        "panel_tree_pairs.csv": pairs,
        "panel_tree_flow.csv": flow,
        "panel_tree_decision.csv": decisions(scores, pairs),
    }


def run(root, paired, refs, first, published):
    private(root)
    src = root / "hierarchy_plans"
    prior = root / "swap_checked"
    a, idx = inputs(src, "all", "plan_panel_hierarchy")
    b, ff = inputs(prior, "all", "grade_interface_swaps")
    if not (
        a["fit"] == digest(root / "hierarchy_fit/all/done.json")
        and a["paired"] == digest(paired / "paired.json")
        and digest(prior / "all/done.json") == PRIOR
        and a["prior"] == b["pred"] == SOURCE
        and a["spec"] == digest(SPEC)
        and b["refs"] == digest(refs)
    ):
        raise ValueError("Changed assessment")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **a["helpers"],
            **b["helpers"],
            **signature(
                (
                    "plan_panel_hierarchy",
                    "grade_interface_swaps",
                    "grade_typed_links",
                    "grade_crossing_factors",
                    "audit_crossing_support",
                    "probe_panel_occupancy",
                    "cluster_plan_rules",
                    "score_coupled_images",
                    "propose_bundle_graphs",
                )
            ),
        },
        "pred": digest(src / "all/done.json"),
        "fit": a["fit"],
        "prior": PRIOR,
        "spec": a["spec"],
        "refs": b["refs"],
    }
    out = root / "hierarchy_grade"
    if published:
        old, files = inputs(out, "all", Path(__file__).stem)
        if old != meta:
            raise ValueError("Study changed")
    truth = cohort(paired, refs)
    d, _, _ = menu(root)
    rows = []
    for i in PILOT if first else range(1, 501):
        row = checked(src, idx, i)
        prev = checked(prior, ff, i)
        if row["input"] != prev["input"][0]:
            raise ValueError("Changed image")
        target, v, _ = reference(json.loads(truth[i - 1]["geometry_text"]))
        scores = {
            k: score(d, np.array(row["logits"][k]), row["plans"][k], target, v)
            for k in METHODS
        }
        if any(scores["flat"][t] != prev["scores"]["vertical"][t] for t in METRICS):
            raise ValueError("Flat changed")
        name = f"case_{i:03d}.json"
        r = {
            "rank": i,
            "input": [idx[name], ff[name]],
            "scores": scores,
            "group": prev["group"],
            "tags": prev["tags"],
        }
        if published and checked(out, files, i) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Grade changed")
        rows.append(r)
    t = {} if first else tables(rows)
    if published:
        for k, items in t.items():
            if (
                not render(items)
                == (out / "all" / k).read_bytes()
                == (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed aggregate")
        print("Verified conditional mask grades")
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
