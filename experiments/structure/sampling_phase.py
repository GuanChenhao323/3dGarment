"""Shift only the evaluation reference grid and measure multigraph stability."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from score_stitch_program import parse_output, reference

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_novel_counts as model
from experiments.structure import support_coverage as src
from experiments.structure import timing_assignment as assignment
from sewable.eval import metrics
from sewable.gen.stitch_program import compact

SPEC = Path("docs/sampling-phase.md")
STUDY = "sampling_phase"
ARCHIVES = {
    "support_collision": "4ae2cf41921fea5ed0ff80e4735346655a4c30579736184a45ccbdebb2f29209",
    src.STUDY: "4e80fc9def9fa1d6b5e7bbec1ed6ac1442bb5c4932deaca4a86193aea24c14b5",
    **src.ARCHIVES,
}


def grid(poly, samples, quarter):
    if quarter not in range(4):
        raise ValueError("Expected fixed quarter steps")
    p = np.vstack((poly, poly[:1]))
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    length = float(seg.sum())
    if length < 1e-9:
        return poly[:1].copy()
    s = np.r_[0.0, np.cumsum(seg)]
    t = np.linspace(0.0, length, len(samples), endpoint=False) + quarter * length / (
        4 * len(samples)
    )
    out = np.column_stack([np.interp(t, s, p[:, j]) for j in (0, 1)])
    if not quarter and not np.array_equal(out, samples):
        raise ValueError("Evaluation sampler drift")
    return out


def transition(adj, base, current, links):
    if sorted(current) != sorted(base) or sorted(base) != list(range(len(adj))):
        raise ValueError("Invalid permutation")
    a = torch.equal(adj, adj[base][:, base])
    b = torch.equal(adj, adj[current][:, current])
    diff = [tuple(sorted((i, j))) for i, j in zip(base, current, strict=True) if i != j]
    return {
        "changed": int(bool(diff)),
        "slots": len(diff),
        "touch": int(any(k in links for k in diff)),
        "link_slots": sum(k in links for k in diff),
        "compatible": int(b),
        "gain": int(b and not a),
        "loss": int(a and not b),
    }


def evaluate(items, sig, ref, pilot):
    coll, r, prior, row, swap = items
    if (
        coll["input"] != [sig[1]]
        or r["input"] != sig[2:]
        or prior["input"][1:] != sig[3:]
    ):
        raise ValueError("Changed parents")
    if not r["eligible"]:
        return {"eligible": 0}
    links = {
        tuple(z["pair"])
        for z in coll.get("links", [])
        if z["collision"] and z["segment"] <= 1e-6
    }
    if coll["positive"] != r["positive"]:
        raise ValueError("Group drift")
    group = (
        "negligible"
        if links
        else "other"
        if r["positive"]
        else "complete"
        if r["complete"]
        else "miss"
    )
    gt = reference(ref)[0]
    p = parse_output(
        compact(assignment.src.entry(row, "late")["drawing"]["geometry"]), "geometry"
    )[0]
    rev = {
        v: k
        for k, v in assignment.panel_map(swap["results"]["image"]["witness"]).items()
    }
    names = list(gt.panels)
    adj = src.describe(gt, names)[1]
    a = metrics._geoms(p, 2.0, "centroid")
    b = metrics._geoms(gt, 2.0, "centroid")
    phases = []
    perms = []
    for quarter in range(4):
        target = [
            SimpleNamespace(name=z.name, samples=grid(z.poly, z.samples, quarter))
            for z in b
        ]
        match = metrics._match_geoms(a, target, None)
        tab = {i: j for i, j, _ in match["pairs"]}
        perm = [names.index(tab[rev[k]]) for k in names]
        t = transition(adj, r["permutation"], perm, links)
        if quarter == 0 and (
            t["changed"] or t["compatible"] == r["counts"]["graph_changed"]
        ):
            raise ValueError("Baseline drift")
        perms.append(perm)
        phases.append(t)
    return {"eligible": 1, "group": group, "phases": phases, "permutations": perms}


def tables(rows):
    out = []
    for group, n in (
        ("all", 177),
        ("negligible", 19),
        ("other", 39),
        ("miss", 1),
        ("complete", 118),
    ):
        sub = [
            r["phases"]
            for r in rows
            if r["eligible"] and (group == "all" or r["group"] == group)
        ]
        if len(sub) != n:
            raise ValueError("Unexpected group")
        for q in range(4):
            out.append(
                {
                    "group": group,
                    "n": n,
                    "quarter": q,
                    **{k: sum(z[q][k] for z in sub) for k in sub[0][0]},
                }
            )
    both = []
    for group in dict.fromkeys(z["group"] for z in out):
        sub = [
            r["phases"]
            for r in rows
            if r["eligible"] and (group == "all" or r["group"] == group)
        ]
        both.append(
            {
                "group": group,
                "n": len(sub),
                "any_change": sum(any(t["changed"] for t in z) for z in sub),
                "any_link": sum(any(t["touch"] for t in z) for z in sub),
                "both_outcomes": sum(
                    len({t["compatible"] for t in z}) == 2 for z in sub
                ),
            }
        )
    return {"sampling_phase.csv": out, "sampling_stability.csv": both}


def run(root, paired, refs, published, full):
    torch.set_num_threads(1)
    old.private(root)
    cohort = old.cohort(paired, refs)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "paired": old.digest(paired / "paired.json"),
        "refs": old.digest(refs),
        "match": old.digest(Path(model.match.__file__)),
        "metrics": old.digest(Path(metrics.__file__)),
        "selector": old.digest(Path(src.train.__file__)),
        "assignment": old.digest(Path(src.__file__)),
        "source": old.digest(Path(assignment.__file__)),
        "closure": old.digest(Path(assignment.src.__file__)),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Stale protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [f[f"case_{i:03d}.json"] for _, f in arc]
            items = [old.checked(path, f, i) for path, f in arc]
            z = evaluate(items, sig, cohort[i - 1], i <= 8)
            rows.append({"rank": i, "input": sig, **z})
            if i % 25 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)
        if n == 8 and not published and not full:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    p.add_argument("--full", action="store_true")
    run(**vars(p.parse_args()))
