"""Relate the nearest target panel selection rule to archived assignment disagreements."""

import argparse
from pathlib import Path

import torch
from score_stitch_program import parse_output, reference

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_novel_counts as model
from experiments.structure import timing_assignment as src
from experiments.structure import train_panel_extent as train
from sewable.eval import metrics
from sewable.gen.stitch_program import compact

SPEC = Path("docs/support-coverage.md")
STUDY = "support_coverage"
ARCHIVES = {
    src.STUDY: "7213046529a637e17aa7c8eb40bc31430bb710328ee8671571f1d851d13090b1",
    **{k: v for k, v in src.ARCHIVES.items() if k != "timing_rematch"},
}


def describe(p, names):
    index = {name: i for i, name in enumerate(names)}
    v = [
        torch.as_tensor(p.panels[name].vertices, dtype=torch.float32) for name in names
    ]
    idx = torch.cat([torch.full((len(z),), i) for i, z in enumerate(v)])
    adj = torch.zeros(len(v), len(v), dtype=torch.long)
    for s in p.stitches:
        i, j = index[s.a[0]], index[s.b[0]]
        adj[i, j] += 1
        if i != j:
            adj[j, i] += 1
    return train.supports(torch.cat(v), idx, len(v)), adj


def coverage(x, h, adj, perm):
    if sorted(perm) != list(range(len(h))) or x.shape != h.shape:
        raise ValueError("Need a full permutation of target panels")
    pairs, _ = train.choose(h, adj)
    nearest = {tuple(sorted(k)) for k in pairs.tolist()}
    different = train.conflicts(adj)
    dist = (h[:, None, :] - h[None, :, :]).square().mean(2).sqrt()
    eligible = different & (dist >= 0.001)
    order = dist.masked_fill(~eligible, torch.inf).argsort(dim=1, stable=True)
    three = {
        tuple(sorted((i, j)))
        for i, row in enumerate(order.tolist())
        for j in row[:3]
        if eligible[i, j]
    }
    if not nearest.issubset(three):
        raise ValueError("Neighbor sets not nested")
    links = sorted({tuple(sorted((i, j))) for i, j in enumerate(perm) if i != j})
    witness = swap = tied = symmetric = identical = 0
    for i, j in links:
        if not different[i, j]:
            symmetric += 1
        elif not eligible[i, j]:
            identical += 1
        else:
            # Difference of the swapped and correct sums of squared distances.
            delta = (
                2
                * torch.dot(
                    x[i].double() - x[j].double(), h[i].double() - h[j].double()
                ).item()
            )
            witness += int(delta > 1e-6)
            swap += int(delta < -1e-6)
            tied += int(abs(delta) <= 1e-6)
    one = len(nearest.intersection(links))
    top = len(three.intersection(links))
    return {
        "links": len(links),
        "graph_changed": int(not torch.equal(adj, adj[perm][:, perm])),
        "symmetric": symmetric,
        "identical": identical,
        "eligible_links": witness + swap + tied,
        "one": one,
        "three": top,
        "any_one": int(one > 0),
        "all_one": int(one == len(links) > 0),
        "any_three": int(top > 0),
        "all_three": int(top == len(links) > 0),
        "witness": witness,
        "swap": swap,
        "tie": tied,
    }


def evaluate(items, sig, ref, pilot):
    prior, row, swap = items
    if prior["input"][1:] != sig[1:] or prior["eligible"] != row["eligible"]:
        raise ValueError("Parent mismatch")
    if not row["eligible"]:
        return {"eligible": 0}
    p = parse_output(
        compact(src.src.entry(row, "late")["drawing"]["geometry"]), "geometry"
    )[0]
    gt = reference(ref)[0]
    legal = src.panel_map(swap["results"]["image"]["witness"])
    reverse = {v: k for k, v in legal.items()}
    independent = {a: b for a, b, _ in metrics.match_panels(p, gt)["pairs"]}
    names = list(gt.panels)
    slots = [reverse[k] for k in names]
    if set(slots) != set(p.panels) or len(independent) != len(slots):
        raise ValueError("Wrong slots")
    perm = [names.index(independent[k]) for k in slots]
    x, a = describe(p, slots)
    h, b = describe(gt, names)
    if not torch.equal(a, b):
        raise ValueError("Witness changed panel connectivity")
    result = coverage(x, h, a, perm)
    past = prior["results"]["late"]
    positive = int(past["reason"] in ("panel", "both"))
    if positive and not result["graph_changed"]:
        raise ValueError("Positive gap on legal assignment")
    if pilot and metrics.stitch_f1(p, gt)["tp"] != past["matched"]:
        raise ValueError("Different pilot grade")
    return {
        "eligible": 1,
        "positive": positive,
        "miss": prior["miss"],
        "complete": int(past["reason"] == "complete"),
        "permutation": perm,
        "counts": result,
    }


def tables(rows):
    ans = []
    for k, n in (("eligible", 177), ("miss", 59), ("positive", 58), ("complete", 118)):
        chosen = [r["counts"] for r in rows if r.get(k)]
        if len(chosen) != n:
            raise ValueError("Different subset")
        ans.append(
            {"group": k, "n": n, **{f: sum(z[f] for z in chosen) for f in chosen[0]}}
        )
    return {"support_coverage.csv": ans}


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
        "selector": old.digest(Path(train.__file__)),
        "assignment": old.digest(Path(src.__file__)),
        "source": old.digest(Path(src.src.__file__)),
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
