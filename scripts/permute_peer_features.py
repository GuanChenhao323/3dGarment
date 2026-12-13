"""Exhaust the permutations on the uniquely recovered nonmodal development case."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_gather_peers import confirmed
from grade_port_stream import evaluate
from predict_gather_peers import (
    BLIND,
    apply_amounts,
    backbone,
    heads,
    predict,
    prior,
    receiver,
    verify,
)
from predict_receiver import solve
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure
from train_peer_features import LOW, load

from sewable.gen.stitch_program import compact, expand


def weights(graph):
    n = len(graph["slots"])
    a = np.eye(n)
    for (i, j), v in zip(graph["pairs"], graph["scores"], strict=True):
        a[i, j] = a[j, i] = v
    return a


def retained(matrix, order):
    n = len(order)
    if sorted(order) != list(range(n)):
        raise ValueError("Not a permutation")
    return bool(np.array_equal(matrix > 0.5, matrix[order][:, order] > 0.5))


class Capture:
    def __init__(self, layer):
        self.layer = layer

    def __call__(self, x, g, mode, perm):
        self.x = x
        return self.layer(x, g, mode, perm)


@torch.no_grad()
def variants(head, x, slots, codes):
    n = len(slots)
    if n != 4:
        raise ValueError("Different diagnostic case")
    for order in [None, *itertools.permutations(range(n))]:
        perm = torch.tensor(order) if order is not None else torch.arange(n)
        v, _ = head(
            x,
            torch.zeros(n, dtype=torch.long),
            "single" if order is None else "shuffled",
            perm,
        )
        u = x.new_full((len(codes), 2), LOW)
        u[slots, [codes[k][1] for k in slots]] = v
        yield None if order is None else list(order), apply_amounts(codes, u)


def run(
    features,
    data,
    serial,
    plain,
    relations,
    blind,
    coordinates,
    graph,
    fit,
    base,
    baseline,
    pred,
    grade,
    paired,
    refs,
    out,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    layers, small = receiver(coordinates, cfg, plain, relations, False)
    models, tiny = load(fit, cfg, plain, relations, graph, False)
    classifier = heads(relations, plain, cfg)
    _, bf = prior(base)
    _, of = inputs(baseline, "all", "grade_receiver")
    pm, pf = inputs(pred, "all", "predict_peer_features")
    gm, gf = inputs(grade, "all", "grade_peer_features")
    if (
        small
        or tiny
        or not out.resolve().is_relative_to(Path.home().resolve())
        or gm["refs"] != digest(refs)
        or cfg["paired"] != digest(paired / "paired.json")
        or gm["pred"] != digest(pred / "protocol.json")
        or gm["baseline"] != digest(baseline / "all/done.json")
        or pm["base"] != digest(base / "all/done.json")
        or pm["fit"] != digest(fit / "done.json")
        or pm["blind"] != digest(blind / "done.json")
    ):
        raise ValueError("Changed source")
    chosen = []
    structures = []
    for i in range(1, 501):
        v = checked(pred, pf, i)
        g = checked(grade, gf, i)
        if g["input"] != pf[f"case_{i:03d}.json"]:
            raise ValueError("Wrong grade")
        if v["graph"]:
            a = weights(v["graph"])
            order = v["graph"]["shuffle"]
            structures.append(
                [
                    len(order),
                    int(retained(a, order)),
                    int(np.array_equal(a, a[order][:, order])),
                ]
            )
        if (
            g["other"]
            and g["stats"]["peers"]["verified"]
            and not g["stats"]["independent"]["verified"]
        ):
            chosen.append((i, v, g))
    if len(chosen) != 1:
        raise ValueError("Selection changed")
    i, v, g = chosen[0]
    ref = cohort(paired, refs)[i - 1]
    b = checked(base, bf, i)
    old = checked(baseline, of, i)
    if not v["base"] == old["input"] == bf[f"case_{i:03d}.json"]:
        raise ValueError("Mismatched drawing")
    cap = Capture(models["peers"])
    r, w = predict(
        net,
        x[i - 1 : i],
        classifier,
        layers["independent"],
        {**models, "peers": cap},
        verify(blind, BLIND)["prefix"][i - 1],
        read(blind / "prefix/paths.json")[i - 1],
        b,
    )
    if r != v["rules"] or w != v["graph"]:
        raise ValueError("Replay differed")
    d = b["independent"]["drawing"]
    obj = d["geometry"]
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    exact = int(contour_key(*structure(obj)) == target)
    truth = reference(ref)
    ops = expand(obj, r["peers"])
    gt = confirmed(old["proof"]["independent"]["initial"]["ops"], ops)
    ratios = np.array([gt[k][3] for k in w["slots"]])
    same = ratios[:, None] == ratios[None, :]
    a = weights(w)
    if not np.array_equal(a > 0.5, same):
        raise ValueError("Wrong partition")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "baseline": digest(grade / "all/done.json"),
            "input": digest(pred / "all/done.json"),
            "helpers": signature(
                (
                    "predict_peer_features",
                    "train_peer_features",
                    "grade_peer_features",
                    "grade_port_stream",
                    "predict_receiver",
                    "predict_gather_peers",
                    "grade_gather_peers",
                )
            ),
        },
    )
    table = []
    records = []
    for m in ("peers", "shuffled"):
        original = list(range(4)) if m == "peers" else w["shuffle"]
        for order, codes in variants(models[m], cap.x, w["slots"], r[m]):
            name = (
                "self"
                if order is None
                else ("preserved" if retained(a, order) else "broken")
            )
            ev = solve(d, {"program": codes})["program"]
            entry = {
                "drawing": d,
                "solutions": dict.fromkeys(("equal", "program", "measured"), ev),
            }
            stats, proof = evaluate(ref, target, truth, entry, exact)
            result = stats["program"]
            if order == original and (codes != r[m] or result != g["stats"][m]):
                raise ValueError("Installed policy mismatch")
            records.append(
                {
                    "method": m,
                    "subset": name,
                    "order": order,
                    "codes": codes,
                    "solution": ev,
                    "stats": result,
                    "proof": proof["program"],
                }
            )
        for name, count in (("self", 1), ("preserved", 8), ("broken", 16)):
            group = [
                z["stats"] for z in records if z["method"] == m and z["subset"] == name
            ]
            if len(group) != count:
                raise ValueError("Changed partition")
            table.append(
                {
                    "n": 500,
                    "designs": 1,
                    "method": m,
                    "subset": name,
                    "orders": count,
                    **{
                        k: sum(v[k] for v in group)
                        for k in ("valid", "t2", "verified", "over", "t1_fail")
                    },
                }
            )
    control = []
    for label, z in (
        ("all", structures),
        ("three", [v for v in structures if v[0] >= 3]),
    ):
        control.append(
            {
                "n": 500,
                "subset": label,
                "designs": len(z),
                "same_partition": sum(v[1] for v in z),
                "identical": sum(v[2] for v in z),
            }
        )
    record_json(
        out / "study.json",
        json.loads(
            compact(
                {"source": digest(out / "protocol.json"), "rank": i, "records": records}
            )
        ),
    )
    finish(
        out,
        "all",
        {"study.json": digest(out / "study.json")},
        {"summary.csv": table, "control.csv": control},
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "blind",
        "coordinates",
        "graph",
        "fit",
        "base",
        "baseline",
        "pred",
        "grade",
        "paired",
        "refs",
        "out",
    ):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
