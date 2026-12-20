"""Whole-curve transfer on the archived exact plans. All reference queries are diagnostic."""

import argparse
import json
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_exact_witness import pairs
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from stitch_topology import structure
from witness_closure import supplied
from witness_dimensions import assess

from experiments.structure.evaluate_walk import check as base_check
from sewable.gen.stitch_program import compact, expand
from sewable.gen.train import target_of

SPEC = Path("docs/panel-library.md")
DIM = "436f0a2e064a23f41a3c48a0ee4f4165b8f39b4d6304d1550560d40f5dcd1610"
LIMIT = 32
METHODS = ("predicted", "nearest", "restricted", "reference_query", "both")
SOURCES = {
    "witness_dimensions": "witness_dimensions",
    "witness_closure": "witness_closure",
    "exact_witness": "draw_exact_witness",
    "full_incidence": "full_incidence",
}


def centered(x):
    v = np.asarray(x, float)
    if v.ndim != 2 or v.shape[1] != 2 or len(v) < 2 or not np.isfinite(v).all():
        raise ValueError("Invalid outline")
    return v - v.mean(0)


def masks(obj):
    sizes, links = structure(obj)
    sewn = {x for a, b, _ in links for x in (a, b)}
    flags = {p: tuple((p, i) in sewn for i in range(n)) for p, n in sizes.items()}
    if sum(map(sum, flags.values())) != 2 * len(links):
        raise ValueError("Stitch endpoint missing or repeated")
    return flags


def shift(x, j):
    return x[j:] + x[:j]


def catalog(stream, needed):
    slots = defaultdict(list)
    for rank, obj in stream:
        flags = masks(obj)
        for t, p in enumerate(obj["panels"]):
            mask = flags[p["name"]]
            for j in range(len(mask)):
                key = shift(mask, j)
                if key in needed:
                    slots[key].append(((rank, t, j), p))
    return {
        k: (v, np.stack([centered(shift(p["verts"], token[2])) for token, p in v]))
        for k, v in slots.items()
    }


def train(paired, val, n):
    seen = set()
    for i, r in enumerate(islice(records(paired / "geometry.train.jsonl"), n), 1):
        key = r["design_id"]
        if r["split"] != "train" or key in seen or any(r[k] in val[k] for k in val):
            raise ValueError("Split overlap")
        seen.add(key)
        yield i, json.loads(target_of(r))
    if len(seen) != n:
        raise ValueError("Short training stream")


def distance(matrix, q):
    delta = matrix - centered(q)
    return np.einsum("ijk,ijk->i", delta, delta) / matrix.shape[1]


def predict(bank, obj):
    flags = masks(obj)
    result = []
    for p in obj["panels"]:
        key = flags[p["name"]]
        if key not in bank:
            result.append((key, []))
            continue
        _, x = bank[key]
        idx = np.argsort(distance(x, p["verts"]), kind="stable")[:LIMIT]
        result.append((key, idx.tolist()))
    return result


def graft(query, entry):
    (_, _, j), p = entry
    if len(p["edges"]) != len(query["edges"]):
        raise ValueError("Slot count drift")
    return {**query, **{k: shift(p[k], j) for k in ("verts", "edges")}}


def select(bank, obj, shortlist, targets):
    picks = []
    alternatives = {m: [] for m in METHODS[1:4]}
    for p, (key, indices) in zip(obj["panels"], shortlist, strict=True):
        if not indices:
            picks.append({"ids": []})
            for v in alternatives.values():
                v.append(p)
            continue
        entries, x = bank[key]
        d = distance(x, targets[p["name"]]["verts"])
        best = int(d.argmin())
        restricted = min(indices, key=lambda j: (d[j], j))
        idx = {"nearest": indices[0], "reference_query": best, "restricted": restricted}
        for k, j in idx.items():
            alternatives[k].append(graft(p, entries[j]))
        picks.append(
            {
                "ids": [entries[j][0] for j in indices],
                "chosen": {k: entries[j][0] for k, j in idx.items()},
                "rank": indices.index(best) + 1 if best in indices else 0,
                "distance": {k: float(d[j]) for k, j in idx.items()},
            }
        )
    return picks, {m: {**obj, "panels": z} for m, z in alternatives.items()}


def score(w, e, old, ref, bank, obj, shortlist):
    gt, g = reference(ref)
    truth = json.loads(ref["geometry_text"])
    codes, mapping = supplied(e["actions"]["direct"], structure(truth), expected(gt, g))
    names = {u: v for (u, i), (v, j) in mapping.items() if i == j == 0}
    original = {p["name"]: p for p in truth["panels"]}
    target = {k: original[v] for k, v in names.items()}
    if codes != w["rules"]["declared"] or any(
        masks(obj)[k] != masks(truth)[v] for k, v in names.items()
    ):
        raise ValueError("Wrong slot or operation")
    picks, alts = select(bank, obj, shortlist, target)
    ops = expand(obj, codes)
    scores = {"both": old["scores"]["both"]}
    for m, draw in {"predicted": obj, **alts}.items():
        if structure(draw) != structure(obj):
            raise ValueError("Connectivity drift")
        p = parse_output(compact(draw), "geometry")[0]
        scores[m] = assess(p, gt, g, names, ops)
    if (
        scores["predicted"] != old["scores"]["predicted"]
        or scores["both"]["complete"] != 1
    ):
        raise ValueError("Original grade drift")
    return {"picks": picks, "scores": scores}


def gates(z, keep):
    b = z["predicted"]
    ref = z["reference_query"]
    a = z["nearest"]
    bank = ref["complete"] >= 14 and ref["cut"] <= b["cut"]
    return {
        "bank": int(bank),
        "coordinate": int(
            bank
            and 2 * keep >= ref["complete"]
            and z["restricted"]["complete"] >= b["complete"] + 5
        ),
        "autonomous": int(
            a["complete"] >= b["complete"] + 3
            and a["cut"] <= b["cut"]
            and all(a[k] >= b[k] - 1000 * 42 for k in ("iou_ppm", "f1_ppm"))
        ),
    }


def tables(rows):
    counts = []
    support = []
    gate = []
    for flag, tag in [(True, "novel"), (False, "familiar")]:
        g = [r for r in rows if r["novel"] == flag]
        if len(g) != 42:
            raise ValueError("Unmatched group")
        z = {}
        for m in METHODS:
            s = [r["scores"][m] for r in g]
            z[m] = {k: sum(t[k] for t in s) for k in s[0]}
            rec = z[m].copy()
            for k in ("iou_ppm", "f1_ppm", "cd_um"):
                rec[k] = round(rec[k] / 42)
            delta = [
                r["scores"][m]["complete"] - r["scores"]["predicted"]["complete"]
                for r in g
            ]
            counts.append(
                {
                    "support": tag,
                    "method": m,
                    "n": 42,
                    **rec,
                    "gain": sum(x > 0 for x in delta),
                    "loss": sum(x < 0 for x in delta),
                }
            )
        picks = [v for r in g for v in r["picks"] if v["ids"]]
        keep = sum(
            r["scores"]["reference_query"]["complete"]
            * r["scores"]["restricted"]["complete"]
            for r in g
        )
        if flag:
            gate.append(gates(z, keep))
        support.append(
            {
                "support": tag,
                "panels": sum(len(r["picks"]) for r in g),
                "available": len(picks),
                "supported_designs": sum(all(t["ids"] for t in r["picks"]) for r in g),
                "kept_complete": keep,
                **{
                    f"top_{n}": sum(0 < t["rank"] <= n for t in picks)
                    for n in (1, 8, 32)
                },
                **{
                    m + "_sources": sum(
                        len({t["chosen"][m][0] for t in r["picks"] if t["ids"]})
                        for r in g
                    )
                    for m in METHODS[1:4]
                },
            }
        )
    return {
        "panelbank_counts.csv": counts,
        "panelbank_support.csv": support,
        "panelbank_gate.csv": gate,
    }


def run(root, paired, refs, first, published):
    private(root)
    if first and published:
        raise ValueError("Pilot or replay")
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    prior = src["witness_dimensions"][0]["sources"]
    metadata = src["exact_witness"][0]
    cfg = read(paired / "paired.json")
    trainhash = digest(paired / "geometry.train.jsonl")
    if (
        hashes["witness_dimensions"] != DIM
        or any(prior[k] != h for k, h in hashes.items() if k != "witness_dimensions")
        or digest(refs) != metadata["refs"]
        or digest(paired / "paired.json") != metadata["paired"]
        or trainhash != cfg["train"]["geometry"]["sha256"]
    ):
        raise ValueError("Archive drift")
    stamp = {
        "code": digest(Path(__file__)),
        "plan": digest(SPEC),
        "training": trainhash,
        "sources": hashes,
        "refs": digest(refs),
        "helpers": signature(
            (
                *SOURCES.values(),
                "score_rule_recovery",
                "score_coupled_images",
                "score_stitch_program",
                "score_stitch_vertex",
                "guard_cut_geometry",
                "stitch_topology",
            )
        ),
    }
    out = root / "panel_library"
    out.mkdir(exist_ok=True)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base_check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol drift")
    if published:
        base_check(out, "all")
    truth = cohort(paired, refs)
    val = {k: {r[k] for r in truth} for k in ("design_id", "garment_id")}
    order = pairs(root, src["full_incidence"][1], truth)
    subset = order[:2] if first else order
    data = []
    needed = set()
    for u, v in subset:
        for i in (u, v):
            old, w, e = [checked(root / k, src[k][1], i) for k in tuple(src)[:3]]
            if old["input"]["witness_closure"] != src["witness_closure"][1][
                f"case_{i:03d}.json"
            ] or any(t["novel"] != (i == u) for t in (old, w, e)):
                raise ValueError("Unpaired source")
            obj = w["drawings"]["predicted"]["geometry"]
            needed.update(masks(obj).values())
            data.append((i, old, w, e, obj))
    if first:
        small = catalog(train(paired, val, 128), needed)
        for *_, obj in data:
            predict(small, obj)
        print("prefix masks", len(small), flush=True)
        del small
    bank = catalog(train(paired, val, 10000), needed)
    print("loaded", len(bank), "of", len(needed), "masks", flush=True)
    queries = [predict(bank, item[-1]) for item in data]
    saved = {}
    rows = []
    part = "first" if first else "all"
    for j, ((i, old, w, e, obj), selected) in enumerate(
        zip(data, queries, strict=True)
    ):
        stats = score(w, e, old, truth[i - 1], bank, obj, selected)
        row = json.loads(
            compact(
                {
                    "rank": i,
                    "source": digest(out / "protocol.json"),
                    "novel": old["novel"],
                    **stats,
                }
            )
        )
        f = out / f"case_{i:03d}.json"
        if published or not first and j < 4:
            if read(f) != row:
                raise ValueError("Changed result")
        else:
            record_json(f, row)
        saved[f.name] = digest(f)
        rows.append(row)
        if (j + 1) % 20 == 0:
            print("designs", j + 1, flush=True)
    summary = {} if first else tables(rows)
    if not published:
        finish(out, part, saved, summary)
    for k, v in summary.items():
        f = out / part / k
        if (
            render(v) != f.read_bytes()
            or published
            and f.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Changed aggregate")
        print(k, digest(f))
    print(part, digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
