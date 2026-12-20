"""Accept or decline numerical changes at fixed predicted roles."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import private
from predict_stitch_program import digest, read
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from stitch_topology import structure

from experiments.structure import evaluate_walk as base
from experiments.structure import grade_material_slots as grader
from experiments.structure import predict_material_slots as predict
from experiments.structure import sewn_addresses as core
from experiments.structure import two_material_values as two
from experiments.structure.study_merge_stars import index

SPEC = Path("docs/material-slot-acceptance.md")
TRAIN = "c30081df0d1265bacb6192276a6d854d4765ec17bdc4722a2d2c3d06d3ed1bdd"
DEV = "ddd95a91c06418ddd1451585769b40fe2218565210e5c37f373e0358e4342922"
GRADE = "c1fcae84fdc0a80826cefe7c3dfef0cf31e501a27c7e6af15499697bc3bae47e"
STUDY = "material_accept"
LEARN = ("group", "stitch")
ALL = (
    "adaptive",
    "keep",
    *LEARN,
    "select",
    "frequency",
    "best_group",
    "best_stitch",
    "reassign",
)


def role(x):
    return x[:2] if x else 0


def defaults(rows):
    old = []
    adaptive = rows["adaptive"]
    for j, (x, k) in enumerate(zip(adaptive["ops"], adaptive["binding"], strict=True)):
        if k < 0:
            old.append(x)
        else:
            v = next(
                rows[m]["ops"][j]
                for m in ("select", "ordinal", "port")
                if role(rows[m]["ops"][j]) == role(x)
            )
            old.append(v)
    return old


def assignments(row):
    groups = defaultdict(list)
    for j, b in enumerate(row["binding"]):
        if b >= 0:
            groups[b].append(j)
    if set(groups) != set(range(len(row["slots"]))):
        raise ValueError("Bad bindings")
    return {
        "group": [groups[k] for k in sorted(groups)],
        "stitch": [[j] for j, b in enumerate(row["binding"]) if b >= 0],
    }


def describe(g, r, old, I):
    u = r["adaptive"]["ops"]
    k, _, v = u[I[0]]
    offset = int(k == "ease")
    if any((u[j][0], u[j][2]) != (k, v) or role(old[j]) != role(u[j]) for j in I):
        raise ValueError("Mixed assignments")
    edges = g["stitches"]
    pairs = {tuple(sorted((edges[j][0][0], edges[j][1][0]))) for j in I}
    donors = {edges[j][u[j][1]][0] for j in I}
    x = np.array([old[j][2] for j in I])
    vec = [
        offset,
        np.log(len(I)),
        np.log(len(pairs)),
        len(donors),
        v + offset,
        x.mean() + offset,
        x.min() + offset,
        x.max() + offset,
        np.ptp(x),
        np.mean(abs(x - v)),
        np.mean(x < v),
        float(k == "gather" and v == 1.1),
        np.mean((x == 1.1) & (k == "gather")),
    ]
    for m in ("frequency", "free"):
        support = exact = 0
        for j in I:
            a = r[m]["ops"][j]
            if role(a) == role(u[j]):
                support += int(abs(a[2] - v) < abs(a[2] - old[j][2]))
                exact += int(a[2] == v)
        vec.extend((support / len(I), exact / len(I)))
    return np.array(vec)


def fit(x, y):
    x = np.stack(x)
    y = np.array(y, dtype=float)
    mean = x.mean(0)
    scale = x.std(0)
    scale[scale < 1e-10] = 1
    z = (x - mean) / scale
    weight = np.linalg.solve(z.T @ z + 10 * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    return {
        "coef": weight.tolist(),
        "mean": mean.tolist(),
        "sd": scale.tolist(),
        "bias": float(y.mean()),
        "n": len(y),
        "gain": int((y > 0).sum()),
        "loss": int((y < 0).sum()),
    }


def apply(model, x):
    return float((x - model["mean"]) / model["sd"] @ model["coef"] + model["bias"])


def train(root, paired, n):
    folder = root / predict.STUDY / "train/predict"
    files = index(folder, TRAIN)
    if read(folder / "protocol.json")["training"]["paired"] != digest(
        paired / "paired.json"
    ):
        raise ValueError("Different inputs")
    data = {m: ([], []) for m in LEARN}
    for i, key, g in base.rows(paired, "program", 8000, 8000 + n):
        rec = checked(folder, files, i - 8000)
        if key != rec["input"] or rec["graph"] != base.fingerprint(predict.shell(g)):
            raise ValueError("Training pairing")
        r = rec["results"]
        old = defaults(r)
        y = core.labels(g)[1]

        def passed(ops, I, truth=y, obj=g):
            return all(
                base.quality(
                    obj["relations"][j],
                    ops[j],
                    truth[tuple(obj["stitches"][j][0])][2][3],
                )
                == 3
                for j in I
            )

        for m, units in assignments(r["adaptive"]).items():
            for I in units:
                data[m][0].append(describe(g, r, old, I))
                data[m][1].append(
                    int(passed(r["adaptive"]["ops"], I)) - int(passed(old, I))
                )
    return {m: fit(*v) for m, v in data.items()}


def policy(g, r, models):
    old = defaults(r)
    a = r["adaptive"]
    result = {"keep": old}
    decisions = {}
    for m, units in assignments(a).items():
        scores = []
        ops = list(old)
        for I in units:
            z = apply(models[m], describe(g, r, old, I))
            scores.append(z)
            if z > 0:
                for j in I:
                    ops[j] = a["ops"][j]
        decisions[m] = scores
        result[m] = ops
    return {"ops": result, "scores": decisions}


def execute(root, paired, count, models):
    folder = root / predict.STUDY / "development/predict"
    files = index(folder, DEV)
    for i, key, g, _ in predict.queries(paired, root, "development", count):
        rec = checked(folder, files, i)
        if key != rec["input"] or rec["graph"] != base.fingerprint(g):
            raise ValueError("Input drift")
        yield {
            "rank": i,
            "input": files[f"case_{i:03d}.json"],
            **policy(g, rec["results"], models),
        }


def variants(row, old):
    for mask in range(1 << len(row["slots"])):
        yield [
            x if b < 0 or mask & (1 << b) else baseline
            for x, b, baseline in zip(row["ops"], row["binding"], old, strict=True)
        ]


def check_plan(r, g, pred, target, prev):
    shape = core.structure(g)
    truth = core.rings(target, True)
    cache = {}

    def full(ops):
        key = json.dumps(ops)
        if key not in cache:
            cache[key] = core.match(
                core.rings(core.annotated(shape, ops=ops), True), truth
            )
        return int(cache[key] == 4)

    keep = defaults(r)
    a = r["adaptive"]
    orig = a["ops"]
    if keep != pred["ops"]["keep"]:
        raise ValueError("Wrong default")
    for m in LEARN:
        v = pred["ops"][m]
        if len(v) != len(orig) or any(
            t not in (x, y) or role(t) != role(x)
            for t, x, y in zip(v, orig, keep, strict=True)
        ):
            raise ValueError("Unexpected operation")
    allgroups = list(variants(a, keep))
    if pred["ops"]["group"] not in allgroups:
        raise ValueError("Mixed decision in group")
    out = {m: full(r[m]["ops"]) for m in ("adaptive", "select", "frequency")}
    for m, v in out.items():
        if prev[m]["full"] != v:
            raise ValueError("Baseline mismatch")
    out.update({m: full(v) for m, v in pred["ops"].items()})
    out["best_group"] = max(map(full, allgroups))
    opts = {"ordinal": keep, "port_whole": orig}
    out["best_stitch"] = grader.possible(two.allowed(shape, opts, target), [])
    out["reassign"] = prev["adaptive"]["role_fixed"]
    if not (
        max(out["adaptive"], out["keep"], out["group"])
        <= out["best_group"]
        <= out["best_stitch"]
        <= out["reassign"]
        and out["stitch"] <= out["best_stitch"]
    ):
        raise ValueError("Oracle ordering")
    return out


def grade(root, paired, refs, folder, count):
    source = root / predict.STUDY / "development"
    x = index(source / "predict", DEV)
    y = index(source / "grade", GRADE)
    files = read(folder / "all/done.json")["files"]
    truth = cohort(paired, refs)
    if read(source / "grade/protocol.json")["refs"] != digest(refs):
        raise ValueError("Changed references")
    for i, key, g, _ in predict.queries(paired, root, "development", count):
        name = f"case_{i:03d}.json"
        rec = checked(source / "predict", x, i)
        prev = checked(source / "grade", y, i)
        pred = checked(folder, files, i)
        if rec["input"] != key or pred["input"] != x[name] or prev["input"] != x[name]:
            raise ValueError("Unpaired")
        ref = truth[i - 1]
        target = core.annotated(
            structure(json.loads(ref["geometry_text"])), truth=expected(*reference(ref))
        )
        scores = check_plan(rec["results"], g, pred, target, prev["scores"])
        yield {
            "rank": i,
            "input": files[name],
            "full": scores,
            "accept": {
                m: sum(q > 0 for q in values) for m, values in pred["scores"].items()
            },
            "tested": {m: len(values) for m, values in pred["scores"].items()},
            "supply": prev["scores"]["adaptive"]["supply"],
            "original_supply": prev["scores"]["ordinal"]["supply"],
            **{k: prev[k] for k in ("group", "unseen", "novel")},
        }


def tables(rows, split):
    totals = []
    pairs = []
    events = []
    result = {}
    for tag, n in SUPPORT.items():
        sub = [r for r in rows if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Missing cases")
        x = np.array([[r["full"][m] for m in ALL] for r in sub])
        d = x[:, [ALL.index("group")]] - x
        for m, col, delta, stats in zip(
            ALL, x.T, d.T, cluster([r["group"] for r in sub], d), strict=True
        ):
            result[tag, m] = int(col.sum())
            totals.append(
                {
                    "support": tag,
                    "n": n,
                    "method": m,
                    "full": int(col.sum()),
                    "accept": sum(r["accept"].get(m, 0) for r in sub),
                    "tested": sum(r["tested"].get(m, 0) for r in sub),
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
        for label in ("new", "gained", "lost", "other"):

            def event(r, label=label):
                a = r["full"]
                if label == "new":
                    return r["supply"] > r["original_supply"]
                return (
                    a["adaptive"] - a["select"]
                    == {"gained": 1, "lost": -1, "other": 0}[label]
                )

            subset = [r for r in sub if event(r)]
            events.append(
                {
                    "support": tag,
                    "event": label,
                    "n": len(subset),
                    "supply": sum(r["supply"] for r in subset),
                    **{m: sum(r["full"][m] for r in subset) for m in ALL},
                }
            )
    if [result["all", m] for m in ("adaptive", "select", "frequency", "reassign")] != [
        115,
        115,
        116,
        126,
    ]:
        raise ValueError("Prior result mismatch")
    draw = result["all", "group"] >= 118 and all(
        result[t, "group"] >= result[t, "adaptive"] for t in ("unseen", "novel")
    )
    return {
        "slotaccept_counts.csv": totals,
        "slotaccept_pairs.csv": pairs,
        "slotaccept_events.csv": events,
        "slotaccept_gate.csv": [
            {"draw": int(draw), "placement": int(result["all", "best_group"] < 121)}
        ],
    }


def run(root, paired, stage, refs, first, published):
    private(root)
    if (stage == "grade") != (refs is not None):
        raise ValueError("Reference access")
    meta = {
        "code": digest(Path(__file__)),
        "paired": digest(paired / "paired.json"),
        "train": TRAIN,
        "dev": DEV,
        "spec": digest(SPEC),
        "impl": [digest(Path(m.__file__)) for m in (base, predict, core, grader, two)],
    }
    out = root / STUDY / stage
    count = 8 if first else 500
    if stage == "grade":
        folder = root / STUDY / "execute"
        base.check(folder, "all")
        plan = read(folder / "protocol.json")
        if any(plan[k] != v for k, v in meta.items()):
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
        if first:
            print("smoke", [(k, x["n"]) for k, x in train(root, paired, 128).items()])
        models = train(root, paired, 2000)
        print(
            "fit",
            [(k, x["n"], x["gain"], x["loss"]) for k, x in models.items()],
            flush=True,
        )
        meta["models"] = models
        stream = execute(root, paired, count, models)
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
