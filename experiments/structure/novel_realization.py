"""Privileged development intervention. No target coordinates enter the drawing model."""

import argparse
import json
from collections import Counter
from pathlib import Path

import anonymous_pattern as anon
import torch
from predict_stitch_program import digest, read
from score_stitch_program import parse_output
from seam_fragments import signature

from experiments.structure import grade_corner_requests as grade
from experiments.structure import novel_realization_stats as stats
from sewable.gen.stitch_program import compact, expand, targets

draw = grade.draw
audit = grade.audit
train = draw.train
store = grade.store
vectors = draw.vectors
prior = draw.prior
STUDY = "novel_realization"
SPEC = Path("docs/novel-realization.md")
ARCHIVES = {
    grade.STUDY: "839370e8531671c83968e8756db59c8c8c545dc6ba7289c0f6ca55242b1edcc4"
}


def supplied(ref):
    obj = json.loads(targets(ref, excluded=Counter())["program"])
    g, t, _, _, _, order, labels = anon.supervision(obj)
    if (
        anon.supervision({**obj, "relations": [0] * len(order)})[1] != t
        or anon.plan(t)[1] != g["stitches"]
        or not all(type(a) is int for a in t)
    ):
        raise ValueError("Changed anonymous actions")
    return g, t, [labels[j] for j in order]


def generate(ctx, layers, i, tokens, declared):
    net, x, cls, rec, vec, _ = ctx
    img = x[i - 1 : i]
    entry = prior.vector.render_choice(net, img, cls, rec, tokens, i, 1.1)
    if not entry["rules"]:
        return {"failure": entry["drawing"]["status"]}
    obj = entry["drawing"]["geometry"]
    rules = {
        "reader": entry["rules"]["independent"],
        "equal": [0] * len(declared),
        "declared": declared,
    }
    for codes in rules.values():
        expand(obj, codes)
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
    owners = {}
    requests_by_owner = {}
    seen = {}

    for name in stats.ARMS:
        m, policy = name.split("_")
        codes = rules["equal" if m == "free" else policy]
        key = (m, compact(codes))
        if key not in seen:
            seen[key] = name
            layer = layers[m] if m in train.MODES else vec["free"]
            y, _, goal, before, after, initial = train.corner.predict(
                layer, z, edges, kind[a], controls, train.corner.labels(codes), top, m
            )
            if not all(t.isfinite().all() for t in (y, goal, before, after, initial)):
                raise ValueError("Nonfinite geometry")
            new = vectors.redraw(
                obj, tokens, kind.tolist(), v[0], mask, (y / 120).asinh()
            )

            drawings[name] = {
                "drawing": new,
                "goals": goal.tolist(),
                "before": initial.tolist(),
                "after": after.tolist(),
            }
            requests_by_owner[name] = {}
        owner = owners[name] = seen[key]
        requests_by_owner[owner][policy] = rules[policy]
    for name, row in drawings.items():
        row.update(
            prior.exe.legacy.transfer(
                row["drawing"], {"rules": {}, "solutions": {}}, requests_by_owner[name]
            )
        )
    return {"owners": owners, "drawings": drawings, "rules": rules}


def bad(q, ops):
    return [j for j, op in enumerate(ops) if audit.residual(q, op) > 3]


def rejection():
    z = dict.fromkeys((*audit.FIELDS, *audit.EXTRA, *stats.FIXED), 0)
    z["generation_rejected"] = 1
    return {"raw": z, "final": z}


def assess(record, arms, rules, ref, gt, anon_gt):
    d = record["drawing"]
    if d["status"] != "ok":
        return {a: rejection() for a in arms}, {"rejection": d["status"]}
    obj = d["geometry"]
    if obj["stitches"] != anon_gt["stitches"] or audit.structure(
        obj
    ) != audit.structure(anon_gt):
        raise ValueError("Changed layout")
    exact = 1
    declared = expand(obj, rules["declared"])
    base, tr, p = audit.initial(d, *gt, None)
    trace = audit.as_trace(tr)
    ctx = audit.mapping_of(p, ref, trace)
    issues = audit.failures(p)
    truth = audit.expected(*gt)
    known = {}
    proof = {"initial": tr, "solutions": {}}
    scores = {}
    for arm in arms:
        method = arm.split("_")[1]
        codes = record["rules"][method]
        if codes != rules[method]:
            raise ValueError("Request drift")
        ops = expand(obj, codes)
        scores[arm] = {}
        for stage, sol in (("raw", grade.RAW), ("final", record["solutions"][method])):
            key = compact(sol)
            if key not in known:
                z, q, detail = audit.geometry(p, ctx, trace, base, issues, sol, exact)
                who = arm + "_" + stage
                proof["solutions"][who] = detail
                known[key] = z, q, who
            z, q, who = known[key]
            proof[arm + "_" + stage] = who
            r = audit.program(q, z, ops, truth, obj["stitches"], trace, exact)
            if r["peak_um"] > (0 if stage == "raw" else 10000):
                raise ValueError("Budget")

            missed = bad(q, declared) if z["valid"] else list(range(len(declared)))
            if method == "declared" and len(missed) != r["self_bad"]:
                raise ValueError("Fixed grade mismatch")
            passed = int(z["valid"] and not missed)
            cut = passed * (1 - z["t1_fail"])
            r.update(
                address=passed,
                address_cut=cut,
                address_miss=cut * (1 - r["joint"]),
                bad_address=len(missed),
            )
            proof[arm + "_" + stage + "_missed"] = missed
            scores[arm][stage] = r
    return scores, proof


def evaluate(ctx, layers, i, hist, ref):
    if not hist["novel"] and i > 8:
        return {"novel": 0}
    gt = audit.reference(ref)
    anon_gt, tokens, declared = supplied(ref)
    if len(declared) != len(audit.expected(*gt)):
        raise ValueError("Lost reference seam")
    target = parse_output(compact(anon_gt), "geometry")[0]
    missed = bad(target, expand(anon_gt, declared))
    batch = generate(ctx, layers, i, tokens, declared)
    scores = {}
    proof = {}
    if "failure" in batch:
        scores = {a: rejection() for a in stats.ARMS}
    else:
        for owner, row in batch["drawings"].items():
            arms = [a for a in stats.ARMS if batch["owners"][a] == owner]
            s, proof[owner] = assess(row, arms, batch["rules"], ref, gt, anon_gt)
            scores.update(s)
        if batch["owners"]["free_reader"] != batch["owners"]["free_declared"]:
            raise ValueError("Unpaired raw")
        if i <= 8 and compact(batch["drawings"]["free_reader"]["drawing"]) != compact(
            prior.free(ctx, i, tokens)
        ):
            raise ValueError("Changed free model")
    if set(scores) != set(stats.ARMS):
        raise ValueError("Missing arm")
    scores["autonomous"] = hist["scores"]["coupled_image"]
    return {
        "novel": int(hist["novel"]),
        "actions": tokens,
        "seams": len(declared),
        "target_bad": missed,
        "generated": batch,
        "scores": scores,
        "proof": proof,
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
            for m in (train, train.corner, prior, grade, stats, anon)
        ],
        "helpers": signature(
            (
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
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(ctx, layers, i, items[0], pop[i - 1]),
        stats.tables,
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
