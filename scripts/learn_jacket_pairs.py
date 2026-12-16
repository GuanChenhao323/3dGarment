"""Score candidate seam pairs from local geometry. No access to external references."""

import argparse
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from decode_jacket_headers import ARMS, folder
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_jacket_headers import streams
from predict_stitch_program import digest, record_json
from scipy.optimize import minimize
from scipy.special import expit
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.core.pattern import Pattern
from sewable.gen.train import target_of


def candidates(p):
    cells = {}
    for name, panel in p.panels.items():
        lo = panel.vertices.min(axis=0)
        span = np.maximum(np.ptp(panel.vertices, axis=0), 1.0)
        for i, e in enumerate(panel.edges):
            a, b = e.start, e.end
            middle = (((a + b) * 0.5 - lo) / span - 0.5) * 2
            chord = b - a
            length = e.length()
            unit = chord / max(np.linalg.norm(chord), 0.001)
            cells[name, i] = (
                np.r_[
                    middle,
                    np.abs(middle),
                    np.abs(unit),
                    np.abs(chord) / span,
                    np.log(max(length, 1.0)),
                    np.log(span),
                    float(e.kind != "line"),
                ],
                length,
            )
    pairs = []
    x = []
    for a, b in combinations(cells, 2):
        if a[0] == b[0]:
            continue
        u, lu = cells[a]
        v, lv = cells[b]
        pairs.append((a, b))
        x.append(
            np.concatenate(
                [u + v, np.abs(u - v), u * v, [abs(lu - lv) / max(lu, lv, 0.001)]]
            )
        )
    return pairs, np.array(x)


def train(examples):
    blocks = []
    for p, weight in examples:
        pairs, x = candidates(p)
        truth = {frozenset((s.a, s.b)) for s in p.stitches}
        y = np.array([float(frozenset(pair) in truth) for pair in pairs])
        if y.sum() != len(p.stitches) or y.sum() == len(y):
            raise ValueError("Expected cross-panel supervision")
        w = weight * 0.5 * np.where(y > 0, 1 / y.sum(), 1 / (len(y) - y.sum()))
        blocks.append((x, y, w))
    x, y, w = map(np.concatenate, zip(*blocks, strict=True))
    w /= w.sum()
    mu = w @ x
    sd = np.sqrt(w @ ((x - mu) ** 2)).clip(0.01)
    z = (x - mu) / sd

    def obj(b):
        logits = z @ b[1:] + b[0]
        d = w * (expit(logits) - y)
        return w @ (np.logaddexp(0, logits) - y * logits) + 0.005 * (
            b[1:] @ b[1:]
        ), np.r_[d.sum(), z.T @ d + 0.01 * b[1:]]

    result = minimize(obj, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B")
    if not result.success:
        raise ValueError(result.message)
    return {"mean": mu.tolist(), "scale": sd.tolist(), "coef": result.x.tolist()}


def predict(x, model):
    return (x - model["mean"]) / model["scale"] @ model["coef"][1:] + model["coef"][0]


def select(pairs, scores, count):
    # Perfect matching with n-2k dummy vertices forces exactly k real-real pairs.
    nodes = list(dict.fromkeys(a for edge in pairs for a in edge))
    if len(nodes) < 2 * count or not np.all(np.isfinite(scores)):
        raise ValueError("Insufficient edges or nonfinite scores")
    g = nx.Graph()
    for (a, b), s in zip(pairs, scores, strict=True):
        g.add_edge(a, b, weight=round(float(s) * 1e8))
    for j in range(len(nodes) - 2 * count):
        for node in nodes:
            g.add_edge(j, node, weight=0)
    links = nx.max_weight_matching(g, maxcardinality=True)
    chosen = sorted(
        sorted((a, b))
        for a, b in links
        if isinstance(a, tuple) and isinstance(b, tuple)
    )
    if 2 * len(links) != len(g) or len(chosen) != count:
        raise ValueError("Infeasible cardinality")
    return [[list(a), list(b)] for a, b in chosen]


def fit(study, src):
    meta, files = inputs(src, "all", "measure_panel_surgery")
    path = study / "paired/program.train.jsonl"
    if digest(path) != meta["training"]:
        raise ValueError("Changed training labels")
    original = {}
    edited = []
    for j in range(1, 656):
        r = checked(src, files, j)
        ok = [
            t
            for t in r["trials"]
            if r["clean"] and t["state"] == "ok" and t["directed"]
        ]
        if ok:
            original[r["train_rank"]] = r["design"]
            edited.extend((Pattern.from_json(t["drawing"]), 1 / len(ok)) for t in ok)
    plain = []
    for j, r in enumerate(records(path), 1):
        if j in original:
            if r["design_id"] != original[j]:
                raise ValueError("Wrong source")
            p, _, _ = parse_output(target_of(r), "program")
            plain.append((p, 1))
    if (len(plain), len(edited)) != (101, 191):
        raise ValueError("Incomplete training")
    return {"original": train(plain), "edited": train(edited)}


def run(study, root):
    d = folder(root)
    out = d / "rewire"
    cases, data = streams(root)
    models = fit(study, d / "surgery")
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "surgery": digest(d / "surgery/all/done.json"),
            "decoded": digest(d / "decoded.json"),
            "helpers": signature(
                (
                    "measure_panel_surgery",
                    "grade_jacket_headers",
                    "decode_jacket_headers",
                    "score_stitch_program",
                    "audit_stitch_novelty",
                )
            ),
            "models": models,
        },
    )
    h = digest(out / "protocol.json")
    files = {}
    for j, (case, entry) in enumerate(zip(cases, data, strict=True), 1):
        results = {}
        for arm in ARMS:
            p, _, _ = parse_output(entry[arm + "_both"]["text"], arm)
            pairs, x = candidates(p)
            results[arm] = {
                method: select(pairs, scores, 4)
                for method, scores in {
                    "length": -x[:, -1],
                    **{k: predict(x, v) for k, v in models.items()},
                }.items()
            }
        name = f"case_{j:03d}.json"
        record_json(
            out / name,
            {"source": h, "rank": j, "external": case["rank"], "results": results},
        )
        files[name] = digest(out / name)
        if j == 1:
            print("First paired prediction complete", flush=True)
    finish(out, "all", files)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
