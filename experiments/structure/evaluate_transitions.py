"""Exact cyclic inference for two candidate vectors per generated bundle."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from audit_bundle_counts import vocabulary
from audit_ordered_instructions import annotated, match, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from cluster_plan_rules import cluster
from decode_boundary_bundles import Decoder
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from ordered_dictionary import Library, solve
from plan_conditional_links import PILOT, private
from plan_typed_links import attach
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure

from experiments.structure import boundary_transitions as fit
from experiments.structure import conditional_role_limit as lim
from experiments.structure import evaluate_recurring as ev
from experiments.structure import evaluate_walk as base
from sewable.gen.stitch_program import compact

STUDY = "cyclic_choice"
ARMS = ("typed", "directed")
METHODS = (
    "single",
    "once",
    "joint",
    "frequency",
    "frequency_joint",
    "shift",
    "shift_joint",
)
METRICS = ("kind", "direction", "full")
DRAW = "3b4c8b24942e581aeaf729c332c901f9370235b5865b1adfe927ff07259ce316"
GRADE = "6a3def2ef329150c117b027c36dd5ff78575ddc88216b5958449f0a3bee5d07d"
FIT = "419a79e8053d18c4284734f0fefbfdacc52b83ad8d68b3f799fd1a57dc3c64df"


def optimize(unary, pairs):
    """Eliminate one binary variable at a time, including fill edges."""
    factors = {(h,): z for h, z in unary.items()}
    factors.update(pairs)
    trace = []
    left = set(unary)
    width = 0
    while left:
        neighbors = {h: set() for h in left}
        for key in factors:
            for h in key:
                neighbors[h].update(key)
        h = min(left, key=lambda x: (len(neighbors[x]), x))
        left.remove(h)
        scope = sorted(neighbors[h])
        rest = tuple(a for a in scope if a != h)
        width = max(width, len(rest))
        if width > 18:
            return None, width
        z = np.zeros([2] * len(scope))
        for key in list(factors):
            if h in key:
                z += factors.pop(key).reshape([2 if a in key else 1 for a in scope])
        axis = scope.index(h)
        trace.append((h, rest, z.argmax(axis=axis)))
        if rest:
            factors[rest] = factors.get(rest, 0.0) + z.max(axis=axis)
    result = {}
    for h, rest, choice in reversed(trace):
        result[h] = int(choice[tuple(result[i] for i in rest)])
    if len(unary) <= 8:

        def value(s):
            return sum(v[s[h]] for h, v in unary.items()) + sum(
                v[s[h], s[j]] for (h, j), v in pairs.items()
            )

        best = max(
            value(dict(zip(unary, b, strict=True)))
            for b in itertools.product(range(2), repeat=len(unary))
        )
        if abs(best - value(result)) > 1e-7:
            raise ValueError("Incorrect maximizer")
    return result, width


def choose(nodes, edges, W, values):
    offers = {h: np.argsort(-v, kind="stable")[:2].tolist() for h, v in values.items()}
    if nodes.keys() != values.keys() or any(
        not np.isfinite(z).all() or len(z) != len(nodes[h]) for h, z in values.items()
    ):
        raise ValueError("Bad potentials")
    unary = {
        h: values[h][ids].astype(float) for h, ids in offers.items() if len(ids) == 2
    }
    pairs = {}
    for a, b, x, y, offset in edges:
        u = np.array(x)[offers[a]]
        v = np.array(y)[offers[b]]
        z = W[offset + 7 * u[:, None] + v[None, :]]
        if a in unary and b in unary:
            key = (min(a, b), max(a, b))
            pairs[key] = pairs.get(key, 0.0) + (z if a < b else z.T)
        elif a in unary:
            unary[a] += z[:, 0]
        elif b in unary:
            unary[b] += z[0, :]
    one = {h: z.copy() for h, z in unary.items()}
    for (a, b), z in pairs.items():
        one[a] += z[:, 0]
        one[b] += z[0, :]
    picks, width = optimize(unary, pairs)

    def decode(indices):
        if indices is None:
            return None
        return {h: ids[indices.get(h, 0)] for h, ids in offers.items()}

    return (
        offers,
        decode({}),
        decode({h: v.argmax() for h, v in one.items()}),
        decode(picks),
        width,
    )


def predict(v, dec, bank, starts, m, W, image, shift):
    selected = (dec.offsets[:-1] + v["picks"]).tolist()
    nodes, edges = fit.layout(m, selected)

    def subset(arr):
        return {h: arr[starts[h] : starts[h + 1]] for h in nodes}

    offers, base, once, joint, width = choose(nodes, edges, W, subset(image))
    _, freq, _, freq_joint, w = choose(nodes, edges, W, nodes)
    _, wrong, _, wrong_joint, k = choose(nodes, edges, W, subset(shift))
    if w != width or k != width:
        raise ValueError("Width mismatch")
    out = {}
    raw = {key: v[key] for key in ("actions", "picks")}
    for method, t in zip(
        METHODS, [base, once, joint, freq, freq_joint, wrong, wrong_joint], strict=True
    ):
        if t is None:
            out[method] = None
            continue
        z = np.zeros(starts[-1])
        for h, i in t.items():
            z[starts[h] + i] = 1.0
        ops = attach(dec, raw, bank, z)["operations"]
        if method == "single" and json.loads(compact(ops)) != v["operations"]:
            raise ValueError("Different original")
        out[method] = {
            "ops": ops,
            "indices": [int(t[h]) for h in nodes],
            "changed": sum(int(t[h] != base[h]) for h in nodes),
        }
    return {
        "outputs": out,
        "options": [[h, ids] for h, ids in offers.items()],
        "width": width,
        "edges": len(edges),
    }


def execute(features, data, serial, plain, root, paired, ids):
    x, files, meta, fits, dec = ev.workspace(
        features, data, serial, plain, root, paired
    )
    d = root / ev.STUDY / "execute"
    cfg = read(d / "protocol.json")
    if cfg["fit"] != digest(root / ev.model.STUDY / "all/done.json") or cfg[
        "model"
    ] != digest(Path(ev.model.__file__)):
        raise ValueError("Base drift")
    weights = read(root / fit.STUDY / "all.json")
    if weights["source"] != fit.stamp(data, paired):
        raise ValueError("Weights drift")
    W = np.array(weights["weights"])
    bank = meta["bank"]
    m = fit.menu(dec.keys, dec.vocab, bank)
    starts = np.cumsum([0] + [max(1, len(e)) for e in bank])
    scores = lim.logits(root, x, meta, fits)
    index = read(d / "all/done.json")["files"]
    for i in ids:
        src = checked(d, index, i)
        name = f"case_{i:03d}.json"
        if src["input"] != files[name]:
            raise ValueError("Input drift")
        result = {}
        for arm in ARMS:
            v = src["plans"][arm]
            result[arm] = predict(
                v,
                dec,
                bank,
                starts,
                m,
                W,
                scores[arm][i - 1],
                scores[arm][(i - 1 + 250) % 500],
            )
        yield {"rank": i, "input": index[name], "plans": result}


def bound(keys, vocab, bank, plan, offers, target, truth):
    # Each present slot has a single possible mask. To match the panel count,
    # all slots must be used, and each port then forces its unique bundle.
    active = []
    opts = []
    b = []
    start = 0
    for key, vs, j in zip(keys, vocab, plan["picks"], strict=True):
        h = start + j
        if j:
            active.append(key)
            opts.append([(), vs[j]])
            b.extend([[], [bank[h][q] for q in offers[h]] if len(key) == 2 else []])
        start += len(vs)
    if len(target[0]) != sum(len(k) == 1 for k in active):
        raise ValueError("Count mismatch")
    return solve(Library(Decoder(active, opts), b), target, truth, "sewn")


def grade(root, paired, refs, pred, ids):
    old = root / ev.STUDY
    cfg = read(old / "grade/protocol.json")
    if cfg["references"] != digest(refs) or cfg["paired"] != digest(
        paired / "paired.json"
    ):
        raise ValueError("Refs drift")
    source = read(old / "execute/all/done.json")["files"]
    past = read(old / "grade/all/done.json")["files"]
    index = read(pred / "all/done.json")["files"]
    meta = ev.model.original(root, "all")
    keys, vocab = vocabulary(meta)
    cohort_rows = cohort(paired, refs)
    for i in ids:
        row = checked(pred, index, i)
        p = checked(old / "execute", source, i)
        g = checked(old / "grade", past, i)
        if g["input"] != row["input"] or g["input"] != source[f"case_{i:03d}.json"]:
            raise ValueError("Unmatched plan")
        r = cohort_rows[i - 1]
        target = annotated(
            structure(json.loads(r["geometry_text"])), truth=expected(*reference(r))
        )
        truth = rings(target, False), rings(target, True)
        result = {}
        for a in ARMS:
            v = p["plans"][a]
            q = row["plans"][a]
            old_score = g["scores"][a]
            scores = {}
            for method, u in q["outputs"].items():
                z = (
                    match(rings(annotated(named(v), ops=u["ops"]), True), truth[1])
                    if u
                    else 0
                )
                if u and (z >= 1) != bool(old_score["oriented"]):
                    raise ValueError("Altered structure")
                scores[method] = z
            if scores["single"] != sum(old_score[k] for k in ("oriented", *METRICS)):
                raise ValueError("Original drift")
            ceiling = (
                bound(keys, vocab, meta["bank"], v, dict(q["options"]), target, truth)
                if old_score["oriented"]
                else {"level": 0}
            )
            if ceiling["level"] < max(scores[k] for k in ("single", "once", "joint")):
                raise ValueError("Bound failure")
            result[a] = {
                "scores": {**scores, "bound": ceiling["level"]},
                "ceiling": ceiling,
                "width": q["width"],
                "changed": {
                    k: u["changed"] if u else -1 for k, u in q["outputs"].items()
                },
            }
        yield {
            "rank": i,
            "input": index[f"case_{i:03d}.json"],
            "result": result,
            **{k: g[k] for k in ("group", "unseen", "novel")},
        }


def tables(rows):
    counts = []
    pairs = []
    stats = {}
    for tag, n in SUPPORT.items():
        sub = [r for r in rows if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Missing designs")
        for a in ARMS:
            values = {}
            z = [r["result"][a] for r in sub]
            for k in (*METHODS, "bound"):
                values[k] = np.array([r["scores"][k] for r in z])[:, None] >= np.arange(
                    2, 5
                )
                changed = np.array([r["changed"].get(k, 0) for r in z])
                item = {
                    "support": tag,
                    "planner": a,
                    "method": k,
                    "n": n,
                    "signed": sum(r["scores"]["single"] >= 1 for r in z),
                    **dict(zip(METRICS, map(int, values[k].sum(0)), strict=True)),
                    "changed": int((changed > 0).sum()),
                    "bundles": int(changed.clip(min=0).sum()),
                    "failed": int((changed < 0).sum()),
                    "max_width": max(r["width"] for r in z),
                }
                counts.append(item)
                stats[tag, a, k] = item
            for control in METHODS:
                if control == "joint":
                    continue
                delta = values["joint"].astype(int) - values[control]
                intervals = cluster([r["group"] for r in sub], delta)
                for k, col, ci in zip(METRICS, delta.T, intervals, strict=True):
                    pairs.append(
                        {
                            "support": tag,
                            "planner": a,
                            "baseline": control,
                            "metric": k,
                            "gain": int((col > 0).sum()),
                            "loss": int((col < 0).sum()),
                            **{
                                m: ci[m]
                                for m in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                            },
                        }
                    )

    def delta(scope="all", arm="typed", control="single", metric="direction"):
        return stats[scope, arm, "joint"][metric] - stats[scope, arm, control][metric]

    advance = (
        delta() >= 5
        and delta("unseen") > 0
        and all(
            delta(control=k) > 0 for k in ("once", "frequency_joint", "shift_joint")
        )
        and delta(metric="full") >= 0
        and delta(arm="directed") > 0
    )
    return {
        "transition_counts.csv": counts,
        "transition_pairs.csv": pairs,
        "transition_gate.csv": [{"advance": int(advance)}],
    }


def run(features, data, serial, plain, root, paired, stage, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if (stage == "grade") != (refs is not None) or first and published:
        raise ValueError("Reference access")
    out = root / STUDY / stage
    out.mkdir(exist_ok=True, parents=True)
    ids = PILOT if first else range(1, 501)
    part = "first" if first else "all"
    d = root / ev.STUDY
    if (
        digest(d / "execute/all/done.json") != DRAW
        or digest(root / fit.STUDY / "all.json") != FIT
    ):
        raise ValueError("Different fit or plans")
    if stage == "grade" and digest(d / "grade/all/done.json") != GRADE:
        raise ValueError("Different scores")
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(fit.SPEC),
        "fit": FIT,
        "train": digest(Path(fit.__file__)),
        "original": DRAW,
        "paired": digest(paired / "paired.json"),
        "helpers": signature(
            (
                "audit_ordered_instructions",
                "ordered_dictionary",
                "audit_bundle_counts",
                "decode_boundary_bundles",
                "audit_realized_graphs",
                "plan_typed_links",
                "read_bundle_roles",
                "cluster_plan_rules",
                "score_coupled_images",
                "score_rule_recovery",
                "score_stitch_program",
                "stitch_topology",
            )
        ),
        "inference": [digest(Path(m.__file__)) for m in (lim, ev, ev.model, base)],
    }
    if stage == "grade":
        pred = root / STUDY / "execute"
        base.check(pred, "all")
        if (
            read(pred / "protocol.json") != stamp
            or len(read(pred / "all/done.json")["files"]) != 500
        ):
            raise ValueError("Unsealed outputs")
        stamp.update(
            {
                "references": digest(refs),
                "control": GRADE,
                "pred": digest(pred / "all/done.json"),
            }
        )
        stream = grade(root, paired, refs, pred, ids)
    else:
        stream = execute(features, data, serial, plain, root, paired, ids)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol drift")
    if published:
        base.check(out, "all")
    source = digest(out / "protocol.json")
    saved = {}
    rows = []
    for i, r in zip(ids, stream, strict=True):
        if i != r["rank"]:
            raise ValueError("Missing rank")
        if i % 100 == 0:
            print(stage, i, flush=True)
        obj = json.loads(compact({**r, "source": source}))
        p = out / f"case_{i:03d}.json"
        if published or not first and i in PILOT:
            if read(p) != obj:
                raise ValueError("Drift at rank " + str(i))
        else:
            record_json(p, obj)
        saved[p.name] = digest(p)
        if stage == "grade":
            rows.append(r)
    extra = tables(rows) if rows and not first else {}
    if not published:
        finish(out, part, saved, extra)
    for k, v in extra.items():
        f = out / part / k
        if (
            f.read_bytes() != render(v)
            or published
            and f.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Stale report")
        print(k, digest(f))
    print(stage, part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("stage", choices=("execute", "grade"))
    p.add_argument("--refs", type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
