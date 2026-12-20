"""Learn assignment of predicted numerical values beyond their initial uses."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from cluster_plan_rules import cluster
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import private
from predict_stitch_program import digest, read
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from stitch_topology import structure
from torch import nn

from experiments.structure import accept_material_slots as prev
from experiments.structure import evaluate_walk as base
from experiments.structure import predict_material_slots as predict
from experiments.structure import sewn_addresses as core
from experiments.structure import two_material_values as two
from experiments.structure.study_merge_stars import index

SPEC = Path("docs/material-slot-placement.md")
GRADE = "6d0e9e2f7f5fa6f4fd7514475df5fdea4a5d1e8a057f523dc51abf831091d80d"
STUDY = "material_placement"
METHODS = ("local", "context", "restricted")
LIMITS = ("original", "alternates", "relocate", "both")
LOCAL = 16


def support(other, x, y):
    if prev.role(other) != prev.role(x):
        return [0, 0.0, 0.0, 0]
    return [1, abs(other[2] - x[2]), abs(other[2] - y), int(other[2] == y)]


def examples(g, r):
    a = r["adaptive"]
    old = prev.defaults(r)
    uses = prev.assignments(a)["group"]
    sizes = {p["name"]: len(p["edges"]) for p in g["panels"]}
    degree = Counter(u[0] for p, q, _ in g["stitches"] for u in (p, q))

    def ends(j):
        s = old[j][1]
        edge = g["stitches"][j]
        return edge[s], edge[1 - s]

    def distance(u, z):
        p, i = u
        return min(
            (min(abs(i - j), sizes[p] - abs(i - j)) / sizes[p] for q, j in z if q == p),
            default=1.0,
        )

    for j, x in enumerate(old):
        if not x:
            continue
        u, v = ends(j)
        for idx, (k, y) in enumerate(a["slots"]):
            if k != x[0]:
                continue
            here = int(a["binding"][j] == idx)
            z = [
                int(k == "ease"),
                x[2],
                y,
                abs(x[2] - y),
                int(y > x[2]),
                here,
                int(a["binding"][j] >= 0),
                np.log(len(uses[idx])),
            ]
            for m in ("frequency", "free"):
                z.extend(support(r[m]["ops"][j], x, y))
            if len(z) != LOCAL:
                raise ValueError("Feature drift")
            others = [i for i in uses[idx] if i != j]
            pairs = [ends(i) for i in others]
            z.extend(
                [
                    sum(l[0] == u[0] for l, h in pairs),
                    sum(h[0] == v[0] for l, h in pairs),
                    sum((l[0], h[0]) == (u[0], v[0]) for l, h in pairs),
                    sum(old[i][2] == x[2] for i in others),
                    distance(u, [p for p, q in pairs]),
                    distance(v, [q for p, q in pairs]),
                    degree[u[0]],
                    degree[v[0]],
                ]
            )
            yield j, idx, x, [k, x[1], y], z


def train_data(root, paired, n):
    folder = root / predict.STUDY / "train/predict"
    files = index(folder, prev.TRAIN)
    if read(folder / "protocol.json")["training"]["paired"] != digest(
        paired / "paired.json"
    ):
        raise ValueError("Unknown pairing")
    x = []
    y = []
    for i, key, g in base.rows(paired, "program", 8000, n + 8000):
        rec = checked(folder, files, i - 8000)
        if rec["input"] != key or rec["graph"] != base.fingerprint(predict.shell(g)):
            raise ValueError("Wrong query")
        truth = core.labels(g)[1]
        for j, _, old, new, z in examples(g, rec["results"]):
            t = g["relations"][j]
            length = truth[tuple(g["stitches"][j][0])][2][3]
            x.append(z)
            y.append(
                int(base.quality(t, new, length) == 3)
                - int(base.quality(t, old, length) == 3)
            )
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


def fit(x, y, local, epochs=20):
    torch.manual_seed(1212)
    mu = x.mean(0)
    sd = x.std(0, unbiased=False).clamp_min(1e-6)
    z = (x - mu) / sd
    if local:
        z[:, LOCAL:] = 0
    net = nn.Sequential(
        nn.Linear(x.shape[1], 48),
        nn.SiLU(),
        nn.Linear(48, 24),
        nn.SiLU(),
        nn.Linear(24, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(epochs):
        for idx in torch.randperm(len(y)).split(256):
            loss = (net(z[idx]).flatten() - y[idx]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()

    @torch.no_grad()
    def predict_new(batch):
        q = (batch - mu) / sd
        if local:
            q[:, LOCAL:] = 0
        result = net(q).flatten()
        if not torch.isfinite(result).all():
            raise ValueError("Nonfinite scores")
        return result.tolist()

    return predict_new


def propose(g, r, models):
    items = list(examples(g, r))
    old = prev.defaults(r)
    commands = {m: list(old) for m in METHODS}
    scores = {}
    if items:
        x = torch.tensor([v[4] for v in items], dtype=torch.float32)
        scores = {m: fn(x) for m, fn in models.items()}
        for m in METHODS:
            best = [0.0] * len(old)
            values = scores["context" if m == "restricted" else m]
            for (j, k, _, op, _), v in zip(items, values, strict=True):
                if m == "restricted" and r["adaptive"]["binding"][j] != k:
                    continue
                if v > best[j]:
                    commands[m][j] = op
                    best[j] = v
    return {"commands": commands, "scores": scores}


def execute(root, paired, count):
    folder = root / predict.STUDY / "development/predict"
    files = index(folder, prev.DEV)
    if count == 8:
        x, y = train_data(root, paired, 128)
        for flag in (False, True):
            fit(x, y, flag, 2)(x[:8])
        print("pilot", len(y), flush=True)
    x, y = train_data(root, paired, 2000)
    print("fit", len(y), int((y > 0).sum()), int((y < 0).sum()), flush=True)
    models = {m: fit(x, y, m == "local") for m in METHODS[:2]}
    for i, key, g, _ in predict.queries(paired, root, "development", count):
        r = checked(folder, files, i)
        if r["input"] != key or r["graph"] != base.fingerprint(g):
            raise ValueError("Changed proposal")
        yield {
            "rank": i,
            "input": files[f"case_{i:03d}.json"],
            **propose(g, r["results"], models),
        }


def menus(r):
    a = r["adaptive"]
    d = prev.defaults(r)
    z = {}
    z["default"] = d
    z["assigned"] = a["ops"]
    for m in ("ordinal", "port"):
        z[m] = [
            x if prev.role(x) == prev.role(y) else y
            for x, y in zip(r[m]["ops"], d, strict=True)
        ]
    for j, (k, v) in enumerate(a["slots"]):
        z[str(j)] = [[k, x[1], v] if x and x[0] == k else x for x in d]
    return z


def upper(shape, target, pool):
    # Bits 0..3 permit original, additional defaults, relocation, or both.
    parts = {
        k: core.rings(core.annotated(shape, ops=ops), True) for k, ops in pool.items()
    }
    ref = core.rings(target, True)
    if len(parts["default"]) != len(ref):
        return dict.fromkeys(LIMITS, 0)
    edges = {}
    for i, first in enumerate(parts["default"]):
        for j, right in enumerate(ref):
            options = set()
            for dest in sorted(right):
                link = two.distance.extend(first, right, min(first), dest)
                if link is None:
                    continue
                mask = 15
                for u, v in link.items():
                    if right[v][1] is None or v > right[v][1]:
                        continue
                    hits = 0
                    for k, items in parts.items():
                        if core.quality(items[i][u][3], right[v][3]) == 4:
                            hits |= (
                                15
                                if k in ("default", "assigned")
                                else 10
                                if k in ("ordinal", "port")
                                else 12
                            )
                    mask &= hits
                    if not mask:
                        break
                options.add(mask)
            if options:
                edges[i, j] = options
    return {
        k: int(
            two.feasible(
                len(ref),
                {
                    ij: {0}
                    for ij, choices in edges.items()
                    if any(v & (1 << bit) for v in choices)
                },
                0,
            )
        )
        for bit, k in enumerate(LIMITS)
    }


def grade(root, paired, refs, folder, count):
    source = root / predict.STUDY / "development/predict"
    before = root / prev.STUDY / "grade"
    x = index(source, prev.DEV)
    y = index(before, GRADE)
    files = read(folder / "all/done.json")["files"]
    truth = cohort(paired, refs)
    if read(before / "protocol.json")["refs"] != digest(refs):
        raise ValueError("Reference mismatch")
    for i, key, g, _ in predict.queries(paired, root, "development", count):
        name = f"case_{i:03d}.json"
        rec = checked(source, x, i)
        old = checked(before, y, i)
        pred = checked(folder, files, i)
        if rec["input"] != key or pred["input"] != x[name]:
            raise ValueError("Pair mismatch")
        ref = truth[i - 1]
        target = core.annotated(
            structure(json.loads(ref["geometry_text"])), truth=expected(*reference(ref))
        )
        shape = core.structure(g)
        pool = menus(rec["results"])
        limits = upper(shape, target, pool)
        if (
            limits["original"] != old["full"]["best_stitch"]
            or limits["both"] != old["full"]["reassign"]
        ):
            raise ValueError("Bound drift")
        out = {k: old["full"][k] for k in ("adaptive", "group", "select", "frequency")}
        moved = {}
        t = core.rings(target, True)
        for m, commands in pred["commands"].items():
            options = [
                pool[k]
                for k in pool
                if k in ("default", "assigned") or (k.isdigit() and m != "restricted")
            ]
            if len(commands) != len(pool["default"]) or any(
                c not in [v[j] for v in options] for j, c in enumerate(commands)
            ):
                raise ValueError("Ineligible placement")
            out[m] = int(
                core.match(core.rings(core.annotated(shape, ops=commands), True), t)
                == 4
            )
            if out[m] > limits["original" if m == "restricted" else "relocate"]:
                raise ValueError("Excess recovery")
            moved[m] = sum(
                v not in (a, b)
                for v, a, b in zip(
                    commands, pool["assigned"], pool["default"], strict=True
                )
            )
        yield {
            "rank": i,
            "input": files[name],
            "old": y[name],
            "moved": moved,
            "full": {**out, **limits},
            "new": int(old["supply"] > old["original_supply"]),
            **{k: old[k] for k in ("group", "unseen", "novel")},
        }


def tables(rows, split):
    totals = []
    pairs = []
    combos = []
    result = {}
    for tag, n in SUPPORT.items():
        sub = [r for r in rows if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Missing designs")
        cols = sorted(sub[0]["full"])
        x = np.array([[r["full"][m] for m in cols] for r in sub])
        d = x[:, [cols.index("context")]] - x
        for m, col, delta, stats in zip(
            cols, x.T, d.T, cluster([r["group"] for r in sub], d), strict=True
        ):
            result[tag, m] = int(col.sum())
            totals.append(
                {
                    "support": tag,
                    "n": n,
                    "method": m,
                    "full": int(col.sum()),
                    "new_supply_hits": sum(r["full"][m] * r["new"] for r in sub),
                    "reallocated": sum(r["moved"].get(m, 0) for r in sub),
                    "moved_designs": sum(r["moved"].get(m, 0) > 0 for r in sub),
                }
            )
            pairs.append(
                {
                    "support": tag,
                    "baseline": m,
                    "gain": int((delta > 0).sum()),
                    "loss": int((delta < 0).sum()),
                    **{
                        t: stats[t] for t in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                    },
                }
            )
        for a in (0, 1):
            for b in (0, 1):
                subset = [
                    r for r in sub if [r["full"][k] for k in LIMITS] == [0, a, b, 1]
                ]
                combos.append(
                    {
                        "support": tag,
                        "alternate": a,
                        "relocate": b,
                        "n": len(subset),
                        "new": sum(r["new"] for r in subset),
                        "local": sum(r["full"]["local"] for r in subset),
                        "context": sum(r["full"]["context"] for r in subset),
                    }
                )
    c = result["all", "context"]
    draw = (
        c >= 118
        and all(c > result["all", m] for m in ("restricted", "local"))
        and all(
            result[tag, "context"] >= result[tag, "adaptive"]
            for tag in ("unseen", "novel")
        )
    )
    if sum(r["n"] for r in combos if r["support"] == "all") != 7:
        raise ValueError("Wrong opportunity set")
    return {
        "slotplace_counts.csv": totals,
        "slotplace_pairs.csv": pairs,
        "slotplace_combos.csv": combos,
        "slotplace_gate.csv": [
            {"draw": int(draw), "redirect": int(result["all", "relocate"] < 122)}
        ],
    }


def run(root, paired, stage, refs, first, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    private(root)
    if (stage == "grade") != (refs is not None):
        raise ValueError("Reference access")
    meta = {
        "code": digest(Path(__file__)),
        "paired": digest(paired / "paired.json"),
        "train": prev.TRAIN,
        "dev": prev.DEV,
        "spec": digest(SPEC),
        "impl": [digest(Path(m.__file__)) for m in (base, predict, core, prev, two)],
        "torch": str(torch.__version__),
    }
    out = root / STUDY / stage
    count = 8 if first else 500
    if stage == "grade":
        folder = root / STUDY / "execute"
        base.check(folder, "all")
        if read(folder / "protocol.json") != meta:
            raise ValueError("Frozen prediction mismatch")
        meta.update(
            {
                "prior": GRADE,
                "pred": digest(folder / "all/done.json"),
                "refs": digest(refs),
            }
        )
        stream = grade(root, paired, refs, folder, count)
    else:
        stream = execute(root, paired, count)
    predict.archive(
        out,
        "development",
        first,
        published,
        meta,
        stream,
        tables if stage == "grade" else None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired"):
        p.add_argument(name, type=Path)
    p.add_argument("stage", choices=("execute", "grade"))
    p.add_argument("--refs", type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
