"""Interchange numerical settings only on generated seams with matching roles."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_ordered_instructions import annotated, match, quality, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from stitch_topology import structure

from experiments.structure import evaluate_contact_instructions as old
from experiments.structure import evaluate_walk as base
from sewable.gen.stitch_program import compact

STUDY = "contact_cross"
SPEC = Path("docs/contact-amount-cross.md")
GRADE = "51de038e67cd0e4593788b763d6beec3028b3f575c1dc3eba0f8a73ed9ed0823"
DONORS = ("joint", "separate", "frequency", "shift")
METHODS = ("original", "vector", *DONORS, "reverse", *("shared_" + k for k in DONORS))
FIELDS = (
    "valid",
    "direction",
    "changed",
    "values",
    "role_changes",
    "ordered_changes",
    "same_map",
    "matched",
    "fixed",
    "harmed",
    "full",
    "common",
)


def transfer(codes):
    a = codes["original"]
    result = {"original": a, "vector": codes["joint"]}
    for m in METHODS[2:]:
        rev = m == "reverse"
        key = "joint" if rev else m.removeprefix("shared_")
        donors = DONORS if m.startswith("shared_") else [key]
        out = []
        for i, o in enumerate(a):
            agree = o and all(codes[d][i] and codes[d][i][:2] == o[:2] for d in donors)
            out.append(codes[key][i] if bool(agree) != rev else o)
        result[m] = out
    return result


def common_labels(a, b):
    if a[0].keys() != b[0].keys():
        return None

    def reduced(data):
        sizes, links = data
        endpoints = sorted(links)
        rank = {}
        for p in sizes:
            for i, e in enumerate(v for v in endpoints if v[0] == p):
                rank[e] = (p, i)
        return {rank[u]: (rank[v], f, z) for u, (v, f, z) in links.items()}

    x, y = map(reduced, (a, b))
    if x.keys() != y.keys() or any(x[k][:2] != y[k][:2] for k in x):
        return None
    return [quality(x[k][2], y[k][2]) == 4 for k in sorted(x) if k < x[k][0]]


def evaluate(v, r, earlier, target, ord_ref, exact):
    if "failure" in v:
        return {m: dict.fromkeys(FIELDS, 0) for m in METHODS}
    graph = named(v["partners"])
    codes = transfer(r["codes"])
    cache = {}
    scores = {}
    for m, ops in codes.items():
        before = "vector" if m in ("reverse", "vector") else "original"
        result = earlier["joint" if before == "vector" else "original"]
        k = compact(ops)
        if k not in cache:
            a = annotated(graph, ops=ops)
            u = match(rings(a, True), ord_ref)
            z = match(rings(a, False), exact)
            cache[k] = u, z, common_labels(a, target)
        u, z, hits = cache[k]
        if (
            int(u >= 3) != result["direction"]
            or int(u > 0) != result["oriented"]
            or (
                m == before
                and (int(u == 4), int(z == 4)) != (result["full"], result["common"])
            )
        ):
            raise ValueError("Directed outcome drift")
        prior = codes[before]
        n = sum(x != y for x, y in zip(ops, prior, strict=True))
        changes = sum(
            (x and x[:2] or 0) != (y and y[:2] or 0)
            for x, y in zip(ops, prior, strict=True)
        )
        if changes:
            raise ValueError("Role changed")
        reference_hits = cache[compact(prior)][2]
        fixed = harmed = 0
        if hits is not None:
            d = [int(a) - int(b) for a, b in zip(hits, reference_hits, strict=True)]
            fixed, harmed = d.count(1), d.count(-1)
        scores[m] = {
            "valid": 1,
            "direction": int(u >= 3),
            "changed": int(n > 0),
            "values": n,
            "role_changes": changes,
            "ordered_changes": int(n > 0 and u > 0),
            "same_map": int(hits is not None),
            "matched": len(hits or []),
            "fixed": fixed,
            "harmed": harmed,
            "full": int(u == 4),
            "common": int(z == 4),
        }
    return scores


def rows(root, paired, refs, ids):
    path = root / old.model.STUDY
    graded = path / "grade"
    source = path / "execute"
    check = old.model.stage.model.tr.check
    a = check(graded, GRADE)
    b = check(source, old.BLIND)
    inputs = old.model.archives(root, False)
    if read(graded / "protocol.json")["refs"] != digest(refs):
        raise ValueError("Changed cohort")
    truth = cohort(paired, refs)
    for i in ids:
        g = checked(graded, a, i)
        r = checked(source, b, i)
        p = checked(*inputs, i)
        k = f"case_{i:03d}.json"
        if g["input"][0] != b[k] or r["input"] != inputs[1][k]:
            raise ValueError("Wrong proposals")
        t = truth[i - 1]
        ref = annotated(
            structure(json.loads(t["geometry_text"])), truth=expected(*reference(t))
        )
        order, exact = rings(ref, True), rings(ref, False)
        scores = {
            m: evaluate(p["plans"][m], r["plans"][m], g["scores"][m], ref, order, exact)
            for m in old.model.ARMS
        }
        yield {
            "rank": i,
            "input": a[k],
            "scores": scores,
            **{k: g[k] for k in ("group", "novel", "unseen", "gained")},
        }


def decision(scores):
    s = lambda m: scores["all", "local", m]
    return {
        "draw": int(
            s("joint")["full"] >= s("original")["full"] + 5
            and s("joint")["full"] > max(s("frequency")["full"], s("shift")["full"])
            and s("joint")["common"] >= s("original")["common"]
        )
    }


def tables(result):
    scores = {}
    pairs = []
    metrics = ("full", "common")
    for tag, n in {**SUPPORT, "gained": 28}.items():
        sub = [r for r in result if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Cohort drift")
        for arm in old.model.ARMS:
            values = {}
            for m in METHODS:
                rows = [r["scores"][arm][m] for r in sub]
                scores[tag, arm, m] = {
                    "support": tag,
                    "arm": arm,
                    "method": m,
                    "n": n,
                    **{k: sum(r[k] for r in rows) for k in FIELDS},
                }
                values[m] = np.array([[r[k] for k in metrics] for r in rows])
            for a, b in (
                [("joint", m) for m in ("original", "separate", "frequency", "shift")]
                + [("reverse", "vector")]
                + [("shared_joint", "shared_" + m) for m in DONORS[1:]]
            ):
                diff = values[a] - values[b]
                groups = cluster([r["group"] for r in sub], diff)
                for k, col, ci in zip(metrics, diff.T, groups, strict=True):
                    pairs.append(
                        {
                            "support": tag,
                            "arm": arm,
                            "method": a,
                            "baseline": b,
                            "metric": k,
                            "gain": int((col > 0).sum()),
                            "loss": int((col < 0).sum()),
                            **{
                                q: ci[q]
                                for q in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                            },
                        }
                    )
    return {
        "contact_cross_scores.csv": list(scores.values()),
        "contact_cross_pairs.csv": pairs,
        "contact_cross_gate.csv": [decision(scores)],
    }


def run(root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full run required")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    base.check(root / old.model.STUDY / "grade", "all")
    stamp = {
        "code": digest(Path(__file__)),
        "prior": GRADE,
        "spec": digest(SPEC),
        "refs": digest(refs),
        "parent": old.model.stage.model.stamp(paired),
    }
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
    for i, r in zip(ids, rows(root, paired, refs, ids), strict=True):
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
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
