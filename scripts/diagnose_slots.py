"""After prediction closure only, intervene on panel count, edge counts or reference pairs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_stitch_novelty import records
from panel_slots import ARMS
from predict_slots import combine, models, pairings, query
from predict_stitch_program import digest, read, record_json
from prepare_anonymous import declaration
from score_slots import inputs
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval, write

from sewable.gen.train import target_of

MODES = ("image", "given_count", "given_sizes")
HEADS = ("equal", "geometry", "program")
FAMILIES = ("all", "seam_equal", "ease", "gather")


def pair_graph(sizes, pairs, ignore_flip=False):
    ids = [(p, j) for p, n in enumerate(sizes) for j in range(n)]
    return contour_key(
        dict(enumerate(sizes)),
        [(ids[a], ids[b], 0 if ignore_flip else f) for a, b, f in pairs],
    )


def truth(g):
    sizes, seams = structure(g)
    ids = {
        (p, i): j
        for j, (p, i) in enumerate((p, i) for p, n in sizes.items() for i in range(n))
    }
    pairs = [(ids[a], ids[b], f) for a, b, f in seams]
    if pair_graph(list(sizes.values()), pairs) != contour_key(sizes, seams):
        raise ValueError("Identity changed")
    return list(sizes.values()), pairs


def error(code, pred):
    a, v, _ = declaration(code)
    b, w, _ = declaration(pred)
    same = (a + 1) // 2 == (b + 1) // 2

    def signed(c, t):
        return t if c in (1, 3) else -t

    return [int(same), int(a == b), abs(signed(a, v) - signed(b, w))]


def compare_rules(g, sizes, pairs, nets, z):
    bind = torch.arange(sum(sizes))[None]
    for i, j, _ in pairs:
        bind[0, i] = j
        bind[0, j] = i
    table = {}
    for a in HEADS:
        if a != "equal":
            scores = query(nets[a], z[a], a, sizes, bind)[3][0].numpy()
        by = {k: [] for k in FAMILIES}
        for (i, j, _), code in zip(pairs, g["relations"], strict=True):
            pred = 0 if a == "equal" else combine(scores[i], scores[j])
            e = error(code, pred)
            by["all"].append(e)
            by["seam_equal" if code == 0 else code[0]].append(e)
        table[a] = {
            k: [len(v), *np.sum(v, axis=0).tolist()] for k, v in by.items() if v
        }
    return table


def evaluate_layout(sizes, pairs, target, known, valid):
    return {
        "valid": int(valid),
        "panel_count": int(len(sizes) == len(target)),
        "ordered": int(sizes == target),
        "unordered": int(sorted(sizes) == sorted(target)),
        "connectivity": int(valid and pair_graph(sizes, pairs, True) == known[0]),
        "exact": int(valid and pair_graph(sizes, pairs) == known[1]),
    }


@torch.no_grad()
def diagnose(nets, x, predictions, i, g):
    target, pairs = truth(g)
    known = pair_graph(target, pairs, True), pair_graph(target, pairs)
    z = {a: net.encoder(x) for a, net in nets.items()}
    row = {"rank": i}
    for a, net in nets.items():
        pred = read(predictions / a / f"case_{i:03d}.json")["draw"]
        if pred["rank"] != i:
            raise ValueError("Wrong record")
        original = pred.get("pairs", [])
        ok = pred["status"] == "ok"
        row[a] = {"image": evaluate_layout(pred["sizes"], original, target, known, ok)}
        _, logits = net.panels(z[a], torch.tensor([len(target)]), len(target))
        counts = (logits[0].argmax(1) + 3).tolist()
        cache = {}
        for mode, sizes in (("given_count", counts), ("given_sizes", target)):
            key = tuple(sizes)
            if key not in cache:
                if sizes == pred["sizes"] and "pairs" in pred:
                    cache[key] = original
                else:
                    chosen, flips, _, _ = pairings(net, z[a], a, sizes)
                    cache[key] = [
                        [j, k, f] for (j, k), f in zip(chosen, flips, strict=True)
                    ]
            chosen = cache[key]
            row[a][mode] = evaluate_layout(sizes, chosen, target, known, bool(chosen))
    row["rules"] = compare_rules(g, target, pairs, nets, z)
    return row


def summarize(rows):
    structures = []
    relations = []
    effects = []
    for s in ("total", "seen", "unseen"):
        group = [r for r in rows if s == "total" or r["unseen"] == int(s == "unseen")]
        if not group:
            continue
        for a in ARMS:
            for m in MODES:
                stats = {k: sum(t[a][m][k] for t in group) for k in group[0][a][m]}
                structures.append(
                    {"support": s, "n": len(group), "arm": a, "mode": m, **stats}
                )
        for k in FAMILIES:
            sub = [r["rules"] for r in group if k in r["rules"]["equal"]]
            if not sub:
                continue
            by = {}
            for a in HEADS:
                values = np.array([t[a][k] for t in sub])
                n, f, d, e = values.sum(0)
                by[a] = values[:, 1:] / values[:, :1]
                relations.append(
                    {
                        "support": s,
                        "n": len(sub),
                        "family": k,
                        "arm": a,
                        "seams": int(n),
                        "kind_hits": int(f),
                        "directed_hits": int(d),
                        "abs_log_micro": round(1e6 * e / n),
                    }
                )
            for b in ("equal", "geometry"):
                for metric, (avg, lo, hi) in zip(
                    ("kind", "directed", "abs_log"),
                    interval(by["program"] - by[b]),
                    strict=True,
                ):
                    effects.append(
                        {
                            "support": s,
                            "n": len(sub),
                            "family": k,
                            "control": b,
                            "metric": metric,
                            "diff_micro": avg,
                            "lo_micro": lo,
                            "hi_micro": hi,
                        }
                    )
    return structures, relations, effects


def run(paired, refs, features, data, fit, predictions, out):
    torch.set_num_threads(1)
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    cases, _, unseen = inputs(paired, refs, predictions)
    nets, x, proofs = models(features, data, fit)
    cfg = read(predictions / "protocol.json")
    f = paired / "program.val.jsonl"
    if (
        digest(f) != read(paired / "paired.json")["val"]["program"]["sha256"]
        or cfg["source"] != digest(fit / "protocol.json")
        or cfg["training"] != proofs
        or len(x) != len(cases)
    ):
        raise ValueError("Alignment changed")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "input": digest(predictions / "done.json"),
            "refs": digest(refs),
            "labels": digest(f),
            "helpers": {
                k: digest(Path(__file__).with_name(k + ".py"))
                for k in (
                    "prepare_anonymous",
                    "score_slots",
                    "predict_slots",
                    "stitch_topology",
                    "summarize_visual_mates",
                )
            },
        },
    )
    val = list(records(f))
    if len(val) != 500:
        raise ValueError("Unexpected labels")
    result = []
    for i, c in enumerate(cases, 1):
        r = val[i - 1]
        g = json.loads(target_of(r))
        if (
            r["design_id"] != c["design_id"]
            or r["split"] != "val"
            or list(structure(g)[0])
            != list(structure(json.loads(c["geometry_text"]))[0])
            or structure(g) != structure(json.loads(c["geometry_text"]))
        ):
            raise ValueError("Layout or order changed")
        path = out / f"case_{i:03d}.json"
        if not path.exists():
            row = diagnose(nets, x[i - 1 : i], predictions, i, g)
            row["unseen"] = unseen[i - 1]
            record_json(path, row)
        row = read(path)
        if row["rank"] != i or row["unseen"] != unseen[i - 1]:
            raise ValueError("Wrong resume")
        result.append(row)
        if i % 50 == 0:
            print(i, flush=True)
    for key, arr in zip(
        ("layouts", "relations", "effects"), summarize(result), strict=True
    ):
        write(out / (key + ".csv"), arr)
        print(key, len(arr), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "features", "data", "fit", "predictions", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
