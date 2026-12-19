"""Compare directly enumerated expected changes with empirical token losses."""

import argparse
import json
from collections import Counter
from math import fsum
from pathlib import Path

import numpy as np
import torch
from audit_realized_graphs import named
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from decode_boundary_bundles import Decoder
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from local_choices import FROZEN
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from plan_stitch_risk import Estimate
from predict_stitch_program import digest, read
from scipy.special import softmax
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from train_typed_links import FIT, Slots, backbone, protocol

SPEC = Path("docs/stitch-risk-loss.md")
ARCHIVE = "81090b726660e8d232ae8edeac660f348bc82df384c221e330dea9db0dde85b7"
PAIRS = (
    ("address", "base_typed", "signed"),
    ("joint", "base_typed", "typed"),
    ("joint", "read", "typed"),
    ("read", "address", "typed"),
)


def label(kind, donor, v):
    if kind == "seam_equal":
        return (0, None)
    if kind == "ease":
        return (1, donor)
    if kind != "gather":
        raise ValueError("Unknown command")
    return (2 + int(v > 1.1 + 1e-6), donor)


def tokens(data, truth=None, ops=None):
    sizes, links = data
    bits = {p: [0] * n for p, n in sizes.items()}
    plain = set()
    joint = set()
    for i, (a, b, f) in enumerate(links):
        u = (*pair(a, b), int(f))
        for p, j in (a, b):
            if bits[p][j]:
                raise ValueError("Reused edge")
            bits[p][j] = 1
        if truth is not None:
            k, d, r, _ = truth[pair(a, b)]
            tag = label(k, d, r)
        else:
            op = ops[i]
            tag = label(op[0], (a, b)[op[1]], op[2]) if op else (0, None)
        plain.add(u)
        joint.add((*u, tag))
    return {p: tuple(row) for p, row in bits.items()}, plain, joint


def costs(pred, ref):
    x, a, b = pred
    y, c, d = ref
    panels = len(x.keys() ^ y.keys()) + sum(
        x.get(k) != y.get(k) for k in x.keys() | y.keys()
    )
    signed = len(a ^ c)
    typed = len(b ^ d)
    return {
        "panel": panels,
        "edges": signed,
        "commands": typed,
        "signed": panels + signed,
        "typed": panels + (signed + typed) / 2,
    }


def explicit(dec, model, raw):
    # Enumerate events in named coordinates and reverse the donor via the
    # stream order. No event-matrix indices are used on this path.
    mask = {}
    plain = Counter()
    joint = Counter()
    cur = 0
    for g, key in enumerate(dec.keys):
        a, b = dec.offsets[g : g + 2]
        rows = model["bank"][a:b]
        size = sum(max(1, len(r)) for r in rows)
        probs = iter(softmax(np.asarray(raw[cur : cur + size], dtype=float)))
        cur += size
        for choice, states in zip(dec.vocab[g], rows, strict=True):
            if len(key) == 1:
                mask.setdefault(key[0], {})[tuple(choice)] = float(next(probs))
            elif not choice:
                next(probs)
            else:
                for codes, _, _ in states:
                    prob = float(next(probs))
                    for (i, j, f), code in zip(choice, codes, strict=True):
                        x, y = (key[0], i), (key[1], j)
                        ordered = (y, x) if f >= 2 else (x, y)
                        site = (*pair(x, y), f % 2)
                        tag = (
                            (0, None)
                            if not code
                            else ((code + 1) // 2, ordered[(code - 1) % 2])
                        )
                        plain[site] += prob
                        joint[(*site, tag)] += prob
        if next(probs, None) is not None:
            raise ValueError("Unaccounted label")
    if cur != len(raw):
        raise ValueError("Unaccounted group")
    return mask, plain, joint


def utility(tokens, dist):
    roster, a, b = tokens
    panels, p, q = dist
    value = sum(
        row[roster[s]] + 1 - row[()] if s in roster else 2 * row[()]
        for s, row in panels.items()
    )
    # Event sets iterate in hash order across independent pilot and full processes.
    aa = fsum(2 * p[h] - 1 for h in sorted(a))
    bb = fsum(2 * q[h] - 1 for h in sorted(b))
    return {"signed": value + aa, "typed": value + (aa + bb) / 2}


def audit(raw, plans, ref, m, estimator):
    truth = tokens(
        structure(json.loads(ref["geometry_text"])), truth=expected(*reference(ref))
    )
    dec = estimator.dec
    a, b, _ = estimator.scores(raw)
    dist = explicit(dec, m, raw)
    scores = {}
    actual = {}
    for key, v in plans.items():
        t = tokens(named(v), ops=v["operations"])
        actual[key] = costs(t, truth)
        scores[key] = utility(t, dist)
        idx = dec.offsets[:-1] + v["picks"]
        if abs(a[idx].sum() - scores[key]["signed"]) > 1e-7:
            raise ValueError("Different signed score")
        if key in ("read", "joint") and abs(b[idx].sum() - scores[key]["typed"]) > 1e-7:
            raise ValueError("Different joint score")
    changes = {}
    for arm, base, metric in PAIRS:
        expected_gain = scores[arm][metric] - scores[base][metric]
        if expected_gain < -1e-5:
            raise ValueError("Lost predicted utility")
        result = actual[base][metric] - actual[arm][metric]
        changes[arm + "_" + base] = dict(
            predicted=expected_gain,
            observed=result,
            better=int(result > 0),
            worse=int(result < 0),
            **{
                f: actual[base][f] - actual[arm][f]
                for f in ("panel", "edges", "commands")
            },
        )
    return changes


def tables(rows, first):
    scores = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Lost rows")
        if not g:
            continue
        for arm, base, metric in PAIRS:
            values = [r["delta"][arm + "_" + base] for r in g]
            totals = {k: round(sum(x[k] for x in values), 6) for k in values[0]}
            scores.append(
                dict(
                    support=tag,
                    n=len(g),
                    method=arm,
                    control=base,
                    loss=metric,
                    **totals,
                )
            )
    return {"riskloss_scores.csv": scores}


@torch.no_grad()
def run(features, data, serial, plain, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    base, files = inputs(root / "plans", "all", "plan_conditional_links")
    fit = root / "typed_fit"
    src = fit / "all"
    m = read(src / "done.json")
    old = read(root.parent / "fit/all/done.json")
    if not (
        protocol(data, plain, cfg) == read(fit / "protocol.json")
        and m["source"] == digest(fit / "protocol.json")
        and m["n"] == 10000
        and m["orders"] == cfg["orders"]
        and len(x) == 500
        and base["paired"] == cfg["paired"]
        and base["fit"] == FIT == digest(root.parent / "fit/all/done.json")
        and old["keys"] == m["keys"]
        and old["vocab"] == m["vocab"]
    ):
        raise ValueError("Different training or features")
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in choices]
        for k, choices in zip(keys, m["vocab"], strict=True)
    ]
    decoder = Decoder(keys, vocab)
    parent = torch.tensor(m["parent"])

    baseline, _prior = inputs(root / "typed_draw", "all", "plan_typed_links")
    if digest(root / "typed_draw/all/done.json") != FROZEN[0] or baseline[
        "fit"
    ] != digest(src / "done.json"):
        raise ValueError("Different original")
    model = Slots(x.size(1), [range(j) for j in m["width"]])
    p = src / "typed.pt"
    if digest(p) != m["fits"]["typed"]["hash"] or not np.array_equal(
        decoder.groups[parent.numpy()], model.group.numpy()
    ):
        raise ValueError("Wrong model")
    model.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
    model.eval()
    scores = torch.cat([model.net(x[:112]), model.net(x[112:])]).numpy()
    estimator = Estimate(decoder, m)
    folder = root / "stitch_risk_draw"
    meta, ids = inputs(folder, "all", "plan_stitch_risk")
    if (
        digest(folder / "all/done.json") != ARCHIVE
        or meta["fit"] != baseline["fit"]
        or meta["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Different generator")
    old = root / "stitch_risk_grade"
    grade, index = inputs(old, "all", "grade_stitch_risk")
    if grade["inputs"]["stitch_risk_draw"] != ARCHIVE or grade["refs"] != digest(refs):
        raise ValueError("Wrong grades")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "plan_stitch_risk",
                "grade_stitch_risk",
                "audit_realized_graphs",
                "score_rule_recovery",
                "score_stitch_program",
                "marginal_draw",
            )
        ),
        "plan": digest(SPEC),
        "inputs": [ARCHIVE, digest(old / "all/done.json")],
        "refs": grade["refs"],
        "paired": meta["paired"],
    }
    rows = []
    truth = cohort(paired, refs)
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        r = checked(folder, ids, i)
        v = checked(old, index, i)
        if v["input"]["stitch_risk_draw"] != ids[name] or not all(
            z["valid"] for z in v["scores"].values()
        ):
            raise ValueError("Expected all valid drawings")
        rows.append(
            {
                "rank": i,
                "input": [ids[name], index[name]],
                "unseen": v["unseen"],
                "novel": v["novel"],
                "delta": audit(scores[i - 1], r["plans"], truth[i - 1], m, estimator),
            }
        )
    out = root / "stitch_risk_loss_sorted"
    data = tables(rows, first)
    if not published:
        seal(out, stamp, rows, first, data)
    part = "first" if first else "all"
    m, files = inputs(out, part, Path(__file__).stem)
    if stamp != m or any(
        checked(out, files, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Different evaluation")
    for k, t in data.items():
        path = out / part / k
        if (
            path.read_bytes() != render(t)
            or published
            and path.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Changed aggregate")
        print(k, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
