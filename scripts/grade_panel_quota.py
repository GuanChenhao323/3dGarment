"""Measure count coverage, graph errors and complete drawings from sealed blind choices."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_panel_quota import REUSE, owners
from draw_port_stream import checked
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, METRICS, RULES, evaluate
from panel_quota import counts
from predict_panel_paths import sources
from predict_panel_quota import MODES, lists, select
from predict_stitch_program import digest, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_joint_runs import effect
from score_live_address import cohorts
from score_panel_interfaces import address, witness
from score_panel_paths import measure
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

KEYS = ("both", "degrees", "masks", "exact", "oriented")
PAIRS = (
    [(a + "_quota", a + "_local") for a in ("native", "order")]
    + [
        (a + "_" + p, a + "_old")
        for a in ("native", "order")
        for p in ("local", "quota")
    ]
    + [("order_" + p, "native_" + p) for p in ("old", "local", "quota")]
)


def graphs(truth, raw, local, z, prior):
    before = local["paths"]["local"]
    more = z["extra"]
    n, l = len(raw), len(before)
    indices = [address(a) for _, a in raw]
    for r in more:
        witness(raw, indices, r, "local")
    acts = [a for _, a in raw] + [e["actions"] for e in before + more]
    pools = lists(n, l, z["keep"], len(more))
    if (
        len(set(pools["quota"])) != n + l
        or len(pools["quota"]) != n + l
        or [x[0] for x in z["scores"]]
        != [w for w, _ in raw] + [e["native"] for e in before + more]
        or select(acts, z["scores"], pools) != z["picks"]
        or any(acts[j] != z["actions"][m] for m, j in z["picks"].items())
    ):
        raise ValueError("Changed proposal or selection")
    tuples = [counts(a) for a in acts]
    original = set(tuples[:n])
    reserved = {tuples[i] for i in pools["quota"]} - original
    if len(reserved) != min(z["capacity"], l):
        raise ValueError("Quota mismatch")
    cache = {}

    def score(i):
        if i not in cache:
            desc = measure(shape(acts[i]))
            cache[i] = {k: int(desc[k] == truth[k]) for k in KEYS}
        return cache[i]

    out = {}
    for mode, idx in pools.items():
        val = {
            "added": len(idx) - n,
            "pairs": len({tuples[i] for i in idx}),
            "swaps": len(more) if mode == "quota" else 0,
            "over_cap": int(z["capacity"] > l) if mode == "quota" else 0,
        }
        for k in KEYS:
            val["any_" + k] = int(any(score(i)[k] for i in idx))
        if mode == "quota":
            if val["any_both"] > prior["uncapped_both"] or (
                not val["over_cap"] and val["any_both"] != prior["uncapped_both"]
            ):
                raise ValueError("Count feasibility mismatch")
            recovered = int(val["any_both"] and not out["native_local"]["any_both"])
            for k in KEYS:
                val["rescued_" + k] = recovered * val["any_" + k]
        else:
            val.update({"rescued_" + k: 0 for k in KEYS})
        if mode == "local" and any(
            val["any_" + k] != prior["any_" + k] for k in ("both", "exact", "oriented")
        ):
            raise ValueError("Different Local candidates")
        for method in ("native", "order"):
            name = method + "_" + mode
            j = z["picks"][name]
            out[name] = {
                **val,
                **score(j),
                "substitution": int(j >= n),
                "reserved_winner": int(j >= n + l),
                "changed": int(j != 0),
            }
    return out


def case(ref, records):
    g, v, b, local, k, z, d, _od, og, kd, kg, audit = records
    raw = sources(g, v, b)
    target = measure(structure(json.loads(ref["geometry_text"])))
    actions = z["actions"]
    if (
        owners(actions) != d["owners"]
        or actions["order_old"] != kd["actions"]["order"]
        or kd["picks"]["hybrid"] != k["picks"]["hybrid_old"]
        or z["picks"]["native_old"] != 0
        or z["picks"]["native_local"]
        != (len(raw) + local["picks"]["local"] if local["picks"]["local"] >= 0 else 0)
        or any(
            og[t] != kg[t] or og[t] != audit[t]
            for t in ("unseen", "novel", "population")
        )
    ):
        raise ValueError("Inconsistent reuse")
    structure_stats = graphs(target, raw, local, z, audit["values"]["local"])
    values = {
        "native_old": og["scores"]["base"],
        "native_local": og["scores"]["local"],
        "order_old": kg["scores"]["order"],
    }
    if any(values["native_old"][f] != kg["scores"]["base"][f] for f in FIELDS):
        raise ValueError("Original drawing differs")
    proof = {}
    for m in REUSE:
        if any(values[m][f] != structure_stats[m][f] for f in ("exact", "oriented")):
            raise ValueError("Different baseline")
    for m, e in d["entries"].items():
        if m in REUSE or d["owners"][m] != m:
            raise ValueError("Unnecessary redraw")
        result, trace = evaluate(
            ref,
            target["exact"],
            reference(ref),
            {"drawing": e["drawing"], "solutions": dict.fromkeys(RULES, e["solution"])},
            structure_stats[m]["exact"],
        )
        values[m] = result["program"]
        proof[m] = trace
    scores = {
        m: {**{f: values[d["owners"][m]][f] for f in FIELDS}, **structure_stats[m]}
        for m in MODES
    }
    return scores, proof


def report(rows, first):
    summary = []
    tests = []
    keys = tuple(rows[0]["scores"]["native_old"])
    for tag, group in [("pilot", rows)] if first else cohorts(rows):
        for m in MODES:
            seq = [r["scores"][m] for r in group]
            summary.append(
                {"support": tag, "method": m, "n": len(group), **aggregate(seq, keys)}
            )
        if first or tag not in ("total", "unseen", "new_order"):
            continue
        fields = tuple("any_" + k for k in KEYS) + KEYS + METRICS
        for a, b in PAIRS:
            delta = np.array(
                [
                    [
                        (r["scores"][a][k] - r["scores"][b][k])
                        / (1e6 if k.endswith("_ppm") else 1)
                        for k in fields
                    ]
                    for r in group
                ]
            )
            for k, col, ci in zip(fields, delta.T, interval(delta), strict=True):
                tests.append(effect(tag, a, b, k, col, ci))
    return {"quota.csv": summary, **({"pairs.csv": tests} if tests else {})}


NAMES = (
    "guide_openings",
    "predict_fragment_votes",
    "draw_fragment_votes",
    "predict_panel_interfaces",
    "predict_graph_kernel",
    "predict_panel_quota",
    "draw_panel_quota",
    "draw_panel_interfaces",
    "grade_panel_interfaces",
    "draw_kernel_orders",
    "grade_kernel_orders",
    "audit_panel_interfaces",
)


def verify(records, hh, case=False):
    subset = {
        3: [0, 1, 2],
        4: [0, 1, 2],
        5: [0, 1, 2, 3, 4],
        6: [5] if case else [5, 2],
        7: [3] if case else [3, 2],
        8: [7],
        9: [0, 1, 2, 4],
        10: [9],
        11: [0, 1, 2, 3],
    }
    for i, indices in subset.items():
        observed = records[i]["input" if case else "inputs"]
        if not isinstance(observed, list):
            observed = [observed]
        if observed[: len(indices)] != [hh[j] for j in indices]:
            raise ValueError(f"Broken dependency at {i}")
    if (
        records[8]["input" if case else "inputs"][2]
        != records[10]["input" if case else "inputs"][2]
    ):
        raise ValueError("Different geometry control")


def run(paired, refs, roots, out, first):
    meta, locks = zip(
        *(inputs(p, "all", name) for p, name in zip(roots, NAMES, strict=True)),
        strict=True,
    )
    signatures = [digest(p / "all/done.json") for p in roots]
    verify(meta, signatures)
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[5]["paired"] != digest(paired / "paired.json")
        or any(meta[j]["refs"] != digest(refs) for j in (8, 10, 11))
    ):
        raise ValueError("Incorrect inputs")
    for j in (5, 6):
        _, pilot = inputs(roots[j], "first", NAMES[j])
        if len(pilot) != 8 or any(locks[j][k] != v for k, v in pilot.items()):
            raise ValueError("Pilot changed")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[8]["helpers"],
                **meta[5]["helpers"],
                **meta[10]["helpers"],
                **signature(
                    (
                        *NAMES,
                        "score_panel_interfaces",
                        "score_coupled_images",
                        "panel_quota",
                    )
                ),
            },
            "refs": digest(refs),
            "inputs": signatures,
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        records = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        hashes = [h[f] for h in locks]
        verify(records, hashes, True)
        scores, proof = case(ref, records)
        row = {
            "rank": i,
            "source": stamp,
            "input": hashes,
            "scores": scores,
            **{k: records[8][k] for k in ("population", "unseen", "novel")},
        }
        record_json(out / f, json.loads(compact({**row, "proof": proof})))
        files[f] = digest(out / f)
        rows.append(row)
        if i % 50 == 0:
            print(i, flush=True)
    if len(rows) != (8 if first else 500):
        raise ValueError("Missing designs")
    finish(out, "first" if first else "all", files, report(rows, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paired", type=Path)
    ap.add_argument("refs", type=Path)
    ap.add_argument(
        "roots", type=Path, nargs=len(NAMES), help="Archives in NAMES order"
    )
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
