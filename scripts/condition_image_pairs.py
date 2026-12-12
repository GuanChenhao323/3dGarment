"""Rerank partners with training frequencies conditional on the two endpoint masks."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from decode_image_incidence import Decoder, refs
from diagnose_image_inventory import assess, force
from fit_image_incidence import factors
from predict_stitch_program import digest, read, record_json
from stitch_topology import structure
from summarize_visual_mates import write

from sewable.gen.train import target_of

WEIGHT = 8
MODES = ("image", "given")


def active_masks(g):
    obj = {
        "panels": [
            {"name": k, "verts": [0] * n, "edges": [0] * n}
            for k, n in g["sizes"].items()
        ],
        "stitches": g["stitches"],
    }
    return [f for f in factors(obj) if f[0] != "seam"]


class Conditional:
    def __init__(self, decoder, history):
        self.decoder = decoder
        self.lut = {v: i for i, v in enumerate(decoder.v)}
        self.bits = np.ascontiguousarray(history.T, dtype=bool)
        self.cache = {}

    def counts(self, a, b, j):
        if (a, b, j) not in self.cache:
            where = self.bits[a] & self.bits[b]
            self.cache[a, b, j] = (int((where & self.bits[j]).sum()), int(where.sum()))
        return self.cache[a, b, j]

    def update(self, context, prob):
        p = np.asarray(prob, dtype=float).copy()
        masks = {v[1]: v for v in context if v[0] == "mask"}
        for j in self.decoder.links:
            (x, i), (y, k) = refs(self.decoder.v[j])
            if x not in masks or y not in masks:
                continue
            a, b = masks[x], masks[y]
            if i + 2 >= len(a) or k + 2 >= len(b) or not a[i + 2] or not b[k + 2]:
                continue
            hits, n = self.counts(self.lut[a], self.lut[b], j)
            p[j] = (p[j] * WEIGHT + hits) / (n + WEIGHT)
        return p


def predict(model, graph, prob):
    if graph["status"] != "ok":
        return graph
    context = active_masks(graph)
    d = model.decoder
    scores = d.scores(model.update(context, prob))
    ids = force(d, scores, context, "masks")
    result = d.graph(ids, "joint")
    if result["status"] != "ok" or active_masks(result) != context:
        raise ValueError("A feasible frozen boundary was lost")
    return result


def run(paired, fit, graphs, interventions, out, pilot):
    meta = read(fit / "protocol.json")
    src = paired / "geometry.val.jsonl"
    cfg = read(graphs / "protocol.json")
    if (
        meta["pilot"]
        or meta["paired"] != digest(paired / "paired.json")
        or cfg["fit"] != digest(fit / "protocol.json")
        or cfg["graphs"] != digest(graphs / "graphs.json")
        or read(paired / "paired.json")["val"]["geometry"]["sha256"] != digest(src)
        or any(
            meta["files"][k] != digest(fit / k) for k in ("prob.npy", "inventory.npy")
        )
    ):
        raise ValueError("Changed image predictions")
    d = Decoder(meta["vocabulary"])
    model = Conditional(d, np.load(fit / "inventory.npy", allow_pickle=False))
    probs = np.load(fit / "prob.npy", allow_pickle=False)
    base = read(graphs / "graphs.json")
    cases = list(records(src))
    if not len(base) == len(cases) == len(probs) == 500:
        raise ValueError("Wrong cohort")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "inputs": digest(graphs / "protocol.json"),
            "controls": digest(interventions / "protocol.json"),
            "weight": WEIGHT,
        },
    )
    table = []
    n = 8 if pilot else 500
    for i in range(1, n + 1):
        name = f"case_{i:03d}.json"
        path = out / name
        h = digest(interventions / name)
        if not path.exists():
            # Freeze the unprivileged prediction before reading either diagnostic or target.
            initial = base[i - 1]["joint"]
            image = predict(model, initial, probs[i - 1])
            previous = read(interventions / name)
            given = previous["graphs"]["masks"]
            conditional = predict(model, given, probs[i - 1])
            target = structure(json.loads(target_of(cases[i - 1])))
            controls = {r["method"]: r for r in previous["rows"]}
            if (
                base[i - 1]["rank"] != i
                or controls["joint"]["rank"] != i
                or initial != previous["graphs"]["joint"]
            ):
                raise ValueError("Wrong graph control")
            block = []
            for mode, m, g in (
                ("image", "joint", image),
                ("given", "masks", conditional),
            ):
                a = controls[m]
                b = assess(g, target)
                if any(
                    a[k] != b[k]
                    for k in ("valid", "names", "roster", "mask_exact", "pred")
                ):
                    raise ValueError("Changed conditioning")
                block.append(
                    {
                        "rank": i,
                        "unseen": a["unseen"],
                        "mode": mode,
                        "valid": b["valid"],
                        "baseline": a["exact"],
                        "exact": b["exact"],
                        "gained": int(b["exact"] > a["exact"]),
                        "lost": int(b["exact"] < a["exact"]),
                        "named_before": a["named_exact"],
                        "named_after": b["named_exact"],
                        "tp_before": a["tp"],
                        "tp_after": b["tp"],
                        "pred": b["pred"],
                        "target": a["target"],
                    }
                )
            record_json(
                path, {"source": h, "image": image, "given": conditional, "rows": block}
            )
        stored = read(path)
        if stored["source"] != h or [
            (r["rank"], r["mode"]) for r in stored["rows"]
        ] != [(i, m) for m in MODES]:
            raise ValueError("Mixed designs")
        table.extend(stored["rows"])
        if i % 50 == 0:
            print(i, flush=True)
    totals = []
    for support in ("total", "seen", "unseen"):
        for m in MODES:
            group = [
                r
                for r in table
                if r["mode"] == m
                and (support == "total" or r["unseen"] == int(support == "unseen"))
            ]
            totals.append(
                {
                    "support": support,
                    "mode": m,
                    "n": len(group),
                    **{
                        k: sum(r[k] for r in group)
                        for k in table[0]
                        if k not in ("mode", "rank", "unseen")
                    },
                }
            )
    write(out / ("pilot.csv" if pilot else "summary.csv"), totals)
    print("complete", len(table))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "fit", "graphs", "interventions", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
