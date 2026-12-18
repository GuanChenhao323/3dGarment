"""Grade factored proposals against independent and training-inventory graphs."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from factor_crossings import METHODS, SOURCE, SPEC, WIDTH, menu, vectors
from grade_typed_links import METRICS
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_prefix_beam import compare
from seam_fragments import signature
from stitch_topology import structure

FIRST = "e245f2950ea618727f06b328fd37ea2fb341fd92d005bb329225cdff57664e87"
PRIOR = "192f644b33868b77a50c5cb6ba2c439c9b5770a9c4c78bfd4dd139cbd0763dc1"
CLOSURE = "fe7172c7270d7f62aecd13420fb0ccfefd7f0f652bbd48fd44b05193e82e830d"
CHECK = ("both", "incidence", "oriented", "exact")
SUBSETS = {
    "all": 500,
    "unseen": 111,
    "novel": 42,
    "sampled": 18,
    "known": 4,
    "expanded": 13,
    "outside": 7,
}


def tier(c):
    if not c["novel"]:
        return None
    return {0: "sampled", 2: "known", 3: "expanded", 4: "outside"}[c["level"]]


def score(plans, dec, z, sizes, target):
    fine, broad = dec.costs(z)
    seen = set()
    scores = []
    lower = 0.0
    for p in plans["plans"]:
        ids = np.asarray(p["picks"]) + dec.offsets[:-1]
        code = tuple(dec.codes[ids])
        count = int((np.asarray(p["picks"]) >= sizes).sum())
        if code in seen or p["fine"] < lower - 1e-5 or count != p["added"]:
            raise ValueError("Repeated graph or changed ranking")
        lower = p["fine"]
        seen.add(code)
        try:
            replay = dec.unpack(ids, fine, broad)
        except ValueError as e:
            if str(e) != p.get("failure") or str(e) not in (
                "Too many actions",
                "Too many open seams",
            ):
                raise
            replay = {
                "failure": str(e),
                "picks": p["picks"],
                "fine": float(fine[ids].sum()),
            }
        if {**replay, "added": count} != p:
            raise ValueError("Stale decoding")
        raw = compare(shape(p["actions"]) if "actions" in p else None, target)
        scores.append({"added": count, **{k: raw[k] for k in METRICS}})
    if len(scores) > WIDTH or (plans["stop"] == "width") != (len(scores) == WIDTH):
        raise ValueError("Budget changed")
    return scores


def best(rows):
    out = {}
    for n, key in ((1, "first"), (WIDTH, "four")):
        seq = rows[:n]
        out[key] = {k: max((x[k] for x in seq), default=0) for k in METRICS}
        out[key].update(
            used=int(any(x["added"] for x in seq)),
            new_graph=int(any(x["added"] and x["incidence"] for x in seq)),
            new_exact=int(any(x["added"] and x["exact"] for x in seq)),
            proposals=len(seq),
            fail=sum(1 - x["valid"] for x in seq),
            short=int(len(seq) < n),
        )
    return out


def gate(scores):
    def total(g, k, m, d):
        return next(
            x[d]
            for x in scores
            if x["support"] == g and x["width"] == k and x["method"] == m
        )

    def lead(g, k, d):
        return total(g, k, "open", d) - max(total(g, k, m, d) for m in METHODS[:2])

    novel = lead("novel", "first", "incidence")
    recovery = total("novel", "four", "open", "incidence") - total(
        "novel", "four", "original", "incidence"
    )
    defenses = {k: lead("all", "first", k) for k in CHECK[1:]}
    return {
        "novel_gain": novel,
        "coverage_gain": recovery,
        **defenses,
        "draw": int(novel >= 3 and min(defenses.values()) >= 0),
        "selection": int(recovery >= 3),
    }


def tables(rows):
    counts = []
    pairs = []
    for tag, n in SUBSETS.items():
        seq = [r for r in rows if tag in r["tags"]]
        if len(seq) != n:
            raise ValueError("Changed support")
        for w in ("first", "four"):
            for m in METHODS:
                vals = [r["scores"][m][w] for r in seq]
                counts.append(
                    {
                        "support": tag,
                        "width": w,
                        "method": m,
                        "n": n,
                        **{k: sum(v[k] for v in vals) for k in vals[0]},
                    }
                )
        if tag not in ("all", "novel", "unseen"):
            continue
        keys = [
            (w, m, c, d)
            for w in ("first", "four")
            for m, c in (
                ("open", "original"),
                ("open", "restricted"),
                ("restricted", "original"),
            )
            for d in CHECK
        ]
        delta = np.array(
            [
                [r["scores"][m][w][d] - r["scores"][c][w][d] for w, m, c, d in keys]
                for r in seq
            ]
        )
        for (w, m, c, d), v, z in zip(
            keys, delta.T, cluster([r["group"] for r in seq], delta), strict=True
        ):
            if tag == "all" and z["groups"] != 325:
                raise ValueError("Changed contour grouping")
            pairs.append(
                {
                    "support": tag,
                    "width": w,
                    "method": m,
                    "control": c,
                    "field": d,
                    "gain": int((v > 0).sum()),
                    "loss": int((v < 0).sum()),
                    **z,
                }
            )
    return {
        "factor_crossing_counts.csv": counts,
        "factor_crossing_pairs.csv": pairs,
        "factor_crossing_decision.csv": [gate(counts)],
    }


def run(root, paired, refs, first, published):
    private(root)
    paths = [
        (root / "crossing_plans", "factor_crossings"),
        (root / "swap_plans", "decode_interface_swaps"),
        (root / "swap_checked", "grade_interface_swaps"),
        (root / "swap_closure", "check_interface_closure"),
    ]
    sources = [digest(p / "all/done.json") for p, _ in paths]
    if (
        sources[1:] != [SOURCE, PRIOR, CLOSURE]
        or digest(root / "crossing_plans/first/done.json") != FIRST
    ):
        raise ValueError("Different run")
    meta = []
    files = []
    helpers = {}
    for path, script in paths:
        m, f = inputs(path, "all", script)
        meta.append(m)
        files.append(f)
        helpers.update(m["helpers"])
    if (
        meta[0]["spec"] != digest(SPEC)
        or meta[0]["plans"] != SOURCE
        or meta[1]["paired"] != digest(paired / "paired.json")
        or meta[2]["refs"] != digest(refs)
        or meta[2]["pred"] != SOURCE
        or meta[3]["previous"] != PRIOR
    ):
        raise ValueError("Unpaired inputs")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **helpers,
            **signature(
                tuple(c for _, c in paths)
                + ("score_prefix_beam", "cluster_plan_rules", "score_anonymous_beam")
            ),
        },
        "sources": sources,
        "refs": digest(refs),
        "spec": digest(SPEC),
    }
    out = root / "crossing_grade"
    if published:
        saved, ff = inputs(out, "all", Path(__file__).stem)
        if saved != stamp:
            raise ValueError("Stale grade")
    truth = cohort(paired, refs)
    small, large, factors = menu(root)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = [f[name] for f in files]
        new, raw, prior, closure = [
            checked(p, f, i) for (p, _), f in zip(paths, files, strict=True)
        ]
        if (
            new["input"] != sig[1]
            or prior["input"][0] != sig[1]
            or closure["input"] != sig[2]
            or closure["novel"] != ("novel" in prior["tags"])
        ):
            raise ValueError("Wrong rank")
        target = structure(json.loads(truth[i - 1]["geometry_text"]))
        z = vectors(small, factors, np.asarray(raw["logits"]["vertical"], float))
        cases = {
            k: score(
                new["methods"][k],
                large if k == "open" else small,
                z[k],
                np.diff(small.offsets),
                target,
            )
            for k in METHODS
        }
        if any(
            cases["original"][0][k] != prior["scores"]["vertical"][k] for k in METRICS
        ):
            raise ValueError("Original grade drift")
        tags = prior["tags"] + ([tier(closure)] if closure["novel"] else [])
        r = {
            "rank": i,
            "input": sig,
            "group": prior["group"],
            "tags": tags,
            "cases": cases,
            "scores": {k: best(v) for k, v in cases.items()},
        }
        if published and checked(out, ff, i) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Grade changed")
        rows.append(r)
    t = {} if first else tables(rows)
    if published:
        for k, data in t.items():
            if (
                render(data) != (out / "all" / k).read_bytes()
                or render(data) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed aggregate")
        print("Verified ranked crossing results")
        return
    seal(out, stamp, rows, first, t)
    for name in t:
        print(name, digest(out / "all" / name))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
