"""Transfer declarations by signed sewing order before drawing autonomous plans."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_ordered_instructions import annotated, rings
from predict_stitch_program import digest, read
from scipy.optimize import linear_sum_assignment
from score_stitch_program import parse_output
from seam_fragments import signature

from experiments.structure import grade_corner_requests as grade
from experiments.structure import tuple_signed as signed
from sewable.gen.stitch_program import compact, expand

base = signed.base
draw = grade.draw
train = draw.train
prior = draw.prior
vectors = draw.vectors
audit = grade.audit
store = grade.store
STUDY = "tuple_allocation"
SPEC = Path("docs/tuple-allocation.md")
ARCHIVES = {
    signed.STUDY: "0ef1bffd2495e80b9ba0a3494e78ba44235095ea243edf72506400e39d544f4c",
    **signed.ARCHIVES,
    grade.STUDY: "839370e8531671c83968e8756db59c8c8c545dc6ba7289c0f6ca55242b1edcc4",
}
MODELS = ("free_image", "late_image", "coupled_image")
POLICIES = ("own", "transfer")
CHECKS = (
    "valid",
    "generation_rejected",
    "solver_failed",
    "relation_rejected",
    "self_pass",
    "t1_fail",
    "complete",
    "full_rule",
    "t2",
    "verified",
    "joint",
    "iou_ppm",
    "f1_ppm",
)


def mapping(data, target):
    def parts(z):
        return rings(annotated(z, ops=[0] * len(z[1])), True)

    a, b = parts(data), parts(target)
    if len(a) != len(b):
        raise ValueError("Mismatched components")
    cost = np.full((len(a), len(a)), np.inf)
    options = {}
    for i, p in enumerate(a):
        for j, q in enumerate(b):
            for v in sorted(q):
                m = signed.distance.extend(p, q, min(p), v)
                if m is not None:
                    options[i, j] = m
                    cost[i, j] = 0
                    break
    ii, jj = linear_sum_assignment(cost)
    return {u: v for i, j in zip(ii, jj, strict=True) for u, v in options[i, j].items()}


def transfer(data, target, truth):
    m = mapping(data, target)
    codes = []
    for a, b, _ in data[1]:
        t = m[a], m[b]
        k, d, v, _ = truth[base.old.pair(*t)]
        codes.append(0 if k == "seam_equal" else [k, t.index(d), v])
    return codes, sorted(m.items())


def generate(ctx, layers, i, entry, tokens, codes):
    d = entry["drawing"]
    obj = d["geometry"]
    expand(obj, codes)
    rules = {"equal": [0] * len(codes), "image": codes}
    net, x, cls, _, vec, _ = ctx
    img = x[i - 1 : i]
    h, k, v = vectors.encode(
        net, img, vectors.trajectory(tokens)[None], torch.tensor([len(tokens)])
    )
    (base, sides), _, mask = vectors.states(h[0], k[0], v[0], tokens, cls)
    z = vectors.combine(base, sides, "paired")
    idx, nxt, *_ = vectors.links(tokens)
    a = idx[:, :2].flatten()
    edges = (mask.long().cumsum(0) - 1)[torch.stack([a, nxt[a]], 1)]
    kind = k[0].argmax(1)
    controls = 60 * v[0, a, 2:6].sinh()
    top = vectors.topology(vectors.sizes(tokens), edges, len(z))
    drawings = {}

    free_xy = None
    for name in MODELS:
        m, cond, _ = draw.ARMS[name]
        codes = rules[cond] if cond != "none" else rules["equal"]
        layer = layers[m] if m in train.MODES else vec["free"]
        y, _, goal, before, after, initial = train.corner.predict(
            layer, z, edges, kind[a], controls, train.corner.labels(codes), top, m
        )
        if not all(t.isfinite().all() for t in (y, goal, before, after, initial)):
            raise ValueError("Nonfinite geometry")
        new = vectors.redraw(obj, tokens, kind.tolist(), v[0], mask, (y / 120).asinh())
        if m == "free":
            if compact(new) != compact(d):
                raise ValueError("Free replay")
            free_xy = y
        drawings[name] = {
            "drawing": new,
            "peak_from_free_um": round(1000 * float((y - free_xy).abs().sum(1).max())),
            "goals": goal.tolist(),
            "vectors": before.tolist(),
            "before": initial.tolist(),
            "after": after.tolist(),
        }

    for name, z in drawings.items():
        cache = entry if name == "free_image" else {"rules": {}, "solutions": {}}
        z.update(prior.exe.legacy.transfer(z["drawing"], cache, {"image": codes}))
    return drawings


def evaluate(ctx, layers, i, items, sig, ref):
    source, reach, out, _, new, ps, old_d, old_p, hist = items
    if (
        any(source["input"][k] != sig[k] for k in signed.ARCHIVES)
        or source["novel"] != hist["novel"]
    ):
        raise ValueError("Mixed arms")
    if i > 8 and not source["novel"]:
        return {"novel": 0}
    gt = audit.reference(ref)
    target = audit.structure(json.loads(ref["geometry_text"]))
    truth = audit.expected(*gt)
    seen = {}
    records = {}
    arms = {}
    maps = {}
    for policy in POLICIES:
        arms[policy] = {}
        for arm in signed.ARMS:
            d, p = (old_d, old_p) if arm == "height" else (new, ps)
            entry = d["entries"][d["owners"][arm]]
            plan = p["plans"][arm]
            obj = entry["drawing"]["geometry"]
            data = audit.structure(obj)
            codes = plan["operations"]
            if policy == "transfer":
                if arm not in source["matches"]:
                    continue
                codes, maps[arm] = transfer(data, target, truth)
            key = compact([plan["actions"], codes])
            if key not in seen:
                name = policy + "_" + arm
                seen[key] = name
                batch = generate(ctx, layers, i, entry, plan["actions"], codes)
                scores = {}
                proof = {}
                exact = reach["arms"][arm]["metrics"]["exact"]
                pfree = parse_output(compact(obj), "geometry")[0]
                for model, z in batch.items():
                    drawing = z["drawing"]
                    if (
                        drawing["status"] == "ok"
                        and audit.structure(drawing["geometry"]) != data
                    ):
                        raise ValueError("Generated layout changed")
                    result, proof[model] = grade.assess(
                        z, [model], {"image": codes}, ref, gt, exact, pfree
                    )
                    scores[model] = result[model]
                records[name] = {"batch": batch, "scores": scores, "proof": proof}
            name = seen[key]
            arms[policy][arm] = name
            record = records[name]
            if record["batch"]["free_image"]["drawing"] != entry["drawing"]:
                raise ValueError("Shared action drift")
            if policy == "own":
                for k in CHECKS:
                    if (
                        record["scores"]["free_image"]["final"][k]
                        != out["scores"][arm]["predicted"][k]
                    ):
                        raise ValueError("Baseline mismatch: " + k)
                if arm == "height" and any(
                    record["scores"][k] != hist["scores"][k] for k in MODELS
                ):
                    raise ValueError("Height mismatch")
    return {"novel": source["novel"], "records": records, "arms": arms, "maps": maps}


def measures(r):
    return {
        **{k: r[k] for k in CHECKS},
        "clean": r["self_pass"] * (1 - r["t1_fail"]),
        "clean_complete": r["self_pass"] * (1 - r["t1_fail"]) * r["complete"],
    }


def tables(rows):
    seq = [r for r in rows if r["novel"]]
    if len(seq) != 42:
        raise ValueError("Support")
    totals = {}
    for policy in POLICIES:
        for model in MODELS:
            for stage in ("raw", "final"):
                for arm in (*signed.ARMS, "union"):
                    group = []
                    for r in seq:
                        block = [
                            measures(r["records"][owner]["scores"][model][stage])
                            for a, owner in r["arms"][policy].items()
                            if arm == "union" or arm == a
                        ]
                        if block:
                            group.append(
                                {k: max(v[k] for v in block) for k in block[0]}
                            )
                    z = {k: sum(t[k] for t in group) for k in group[0]}
                    totals[policy, model, stage, arm] = {
                        "policy": policy,
                        "model": model,
                        "stage": stage,
                        "arm": arm,
                        "n": 42,
                        "eligible": len(group),
                        "missing": 42 - len(group),
                        **z,
                    }
    gates = []
    for arm in signed.ARMS:
        f = totals["own", "free_image", "final", arm]
        for m in MODELS[1:]:
            b = totals["own", m, "final", arm]
            gates.append(
                {
                    "arm": arm,
                    "model": m,
                    "gain": b["joint"] - f["joint"],
                    "benefit": int(
                        b["joint"] > f["joint"]
                        and b["t1_fail"] <= f["t1_fail"]
                        and all(b[k] >= f[k] for k in ("iou_ppm", "f1_ppm", "t2"))
                    ),
                }
            )
    f = totals["transfer", "free_image", "final", "union"]
    b = totals["transfer", "coupled_image", "final", "union"]
    delta = {k: b[k] - f[k] for k in ("self_pass", "clean", "complete", "joint")}
    return {
        "tuple_allocation.csv": list(totals.values()),
        "tuple_allocation_gate.csv": gates,
        "tuple_transfer_gate.csv": [
            {
                **delta,
                "address_loss": int(delta["self_pass"] >= 3 and delta["joint"] < 2),
            }
        ],
    }


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    prior_dir,
    trained,
    root,
    paired,
    refs,
    full,
    published,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    weights = [
        digest(p / "done.json") for p in (plain, relations, fit, prior_dir, trained)
    ]
    if weights != read(root / prior.STUDY / "protocol.json")["weights"]:
        raise ValueError("Changed geometry backbone")
    tag = {
        "code": digest(Path(__file__)),
        "archives": ARCHIVES,
        "spec": digest(SPEC),
        "fit": digest(root / train.STUDY / "full/done.json"),
        "paired": digest(paired / "paired.json"),
        "weights": weights,
        "modules": [
            digest(Path(m.__file__))
            for m in (
                train,
                train.corner,
                prior,
                grade,
                draw,
                signed,
                signed.distance,
                base,
            )
        ],
        "helpers": signature(
            (
                "audit_ordered_instructions",
                "grade_neutral_joint",
                "run_free_boundary",
                "score_stitch_vertex",
                "score_rule_recovery",
                "draw_prefix_beam",
                "draw_panel_vectors",
                "predict_stitch_vertex",
                "train_panel_vectors",
                "predict_receiver",
                "free_pair_readout",
                "transfer_typed_links",
            )
        ),
    }
    ctx = prior.model.context(
        features, data, serial, plain, relations, fit, prior_dir, trained, paired
    )
    layers = train.load(root, prior_dir)
    tag["refs"] = digest(refs)
    prev = read(root / grade.STUDY / "protocol.json")
    if any(tag[k] != prev[k] for k in ("refs", "paired")):
        raise ValueError("Source drift")
    check = read(root / signed.STUDY / "protocol.json")
    if (
        any(check[k] != tag[k] for k in ("refs", "paired"))
        or check["code"] != digest(Path(signed.__file__))
        or prev["code"] != digest(Path(grade.__file__))
    ):
        raise ValueError("Study drift")
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(ctx, layers, i, items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior_dir",
        "trained",
        "root",
        "paired",
        "refs",
    ):
        p.add_argument(name, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
