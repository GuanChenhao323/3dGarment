"""Diagnose drawing with supplied anonymous plans, without supplying coordinates."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_conditional_links import backbone, control, draw, heads, load, receivers
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from redraw_drafts import DRAW, stream
from scipy.optimize import linear_sum_assignment
from score_anonymous_beam import shape
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact

PROTOCOL = Path("docs/exact-witness.md")
SOURCES = {
    "draw": "draw_conditional_links",
    "plans": "plan_conditional_links",
    "full_incidence": "full_incidence",
    "local_recombination": "measure_recombination",
}
FIXED = {
    "draw": DRAW,
    "full_incidence": "682f12dc96af18d2d467a70a0c8d07865c7a533e1c7a918dd1c5e8ee56408569",
    "local_recombination": "e600e123eca3adce28541710cab6eef5c22a96854f29e13d9f027ecdd8bf4c93",
}


def matched(counts, novel):
    if len(novel) != len(counts):
        raise ValueError("Missing status")
    left = np.flatnonzero(novel)
    right = np.flatnonzero(np.logical_not(novel))
    x = np.asarray(counts)
    if not len(left) or len(left) > len(right) or x.shape != (len(novel), 2):
        raise ValueError("Invalid comparison")
    cost = np.abs(x[left, None, :] - x[None, right, :]).sum(2)
    i, j = linear_sum_assignment(cost)
    return [(int(a) + 1, int(b) + 1) for a, b in zip(left[i], right[j], strict=True)]


def pairs(root, files, truth):
    flags = [
        checked(root / "full_incidence", files, i)["target"] != "seen"
        for i in range(1, 501)
    ]
    counts = [tuple(map(len, structure(json.loads(r["geometry_text"])))) for r in truth]
    result = matched(counts, flags)
    if len(result) != 42:
        raise ValueError("Wrong novel stratum")
    return result


def exact_actions(target, proof):
    if proof["status"] == "infeasible":
        return None
    if (
        proof["status"] != "feasible"
        or not proof["replay"]["exact"]
        or contour_key(*shape(proof["actions"])) != contour_key(*target)
    ):
        raise ValueError("Changed witness")
    return proof["actions"]


def store_rows(out, stamp, rows, first, extra=None):
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    old = None if first else inputs(out, "first", Path(stamp["code_name"]).stem)[1]
    saved = {}
    for j, r in enumerate(rows):
        i = r["rank"]
        name = f"case_{i:03d}.json"
        row = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if name in saved or (old and j < 4 and checked(out, old, i) != row):
            raise ValueError("Repeated image or changed pilot")
        record_json(out / name, row)
        saved[name] = digest(out / name)
    if len(saved) != (4 if first else 84):
        raise ValueError("Wrong total")
    finish(out, "first" if first else "all", saved, extra)


def direct_stream(target):
    sizes, seams = target
    return stream(
        {
            "panels": [{"name": k, "edges": [None] * n} for k, n in sizes.items()],
            "stitches": seams,
        }
    )


def generate(ctx, root, src, i, ref, novel, partner, pilot):
    obj = json.loads(ref["geometry_text"])
    target = structure(obj)
    direct = direct_stream(target)
    a, d = [checked(root / k, src[k][1], i) for k in ("plans", "draw")]
    original = a["plans"]["joint"]["actions"]
    name = f"case_{i:03d}.json"
    sig = {
        k: f[name] for k, (_, f) in src.items() if novel or k != "local_recombination"
    }
    if d["input"] != sig["plans"] or contour_key(*target) != contour_key(
        *shape(direct)
    ):
        raise ValueError("Misaligned inputs")
    base = d["drawings"][d["owners"]["joint"]]["entries"]["separate"]
    if pilot and compact(
        draw(ctx, i, original, False)["entries"]["separate"]
    ) != compact(base):
        raise ValueError("Control replay")
    acts = {"direct": direct, "shift": direct}
    if novel:
        z = checked(root / "local_recombination", src["local_recombination"][1], i)
        acts["witness"] = exact_actions(
            target, z["results"]["vocabulary"]["proof"]["exact"]
        )
        if not z["novel"] or z["summary"]["vocabulary"]["exact"] != int(
            acts["witness"] is not None
        ):
            raise ValueError("Proof mismatch")
    known = {(i, tuple(original)): "joint"}
    entries = {}
    owners = {}
    for k, t in acts.items():
        if t is None:
            owners[k] = None
            continue
        image = i % 500 + 1 if k == "shift" else i
        owner = known.setdefault((image, tuple(t)), k)
        owners[k] = owner
        if k == owner:
            entries[k] = draw(ctx, image, t, False)["entries"]["separate"]
    return {
        "rank": i,
        "partner": partner,
        "novel": novel,
        "input": sig,
        "actions": acts,
        "owners": owners,
        "entries": entries,
    }


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    prior,
    trained,
    root,
    paired,
    refs,
    first,
):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in SOURCES}
    m = src["draw"][0]
    if not (
        all(hashes[k] == v for k, v in FIXED.items())
        and m["plans"] == hashes["plans"]
        and m["weights"]
        == [digest(p / "done.json") for p in (plain, relations, fit, prior, trained)]
    ):
        raise ValueError("Study mismatch")
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(fit, cfg, plain, relations, False)
    vec, small = control(prior, cfg, plain, relations, fit)
    models = load(trained, cfg, plain, relations)
    ctx = (net, x, heads(relations, plain, cfg), recv["independent"], vec, models)
    if (
        short
        or small
        or len(x) != 500
        or not cfg["paired"]
        == src["plans"][0]["paired"]
        == digest(paired / "paired.json")
    ):
        raise ValueError("Wrong fit")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": hashes,
        "plan": digest(PROTOCOL),
        "paired": cfg["paired"],
        "refs": digest(refs),
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "redraw_drafts",
                    "boundary_bundles",
                    "score_anonymous_beam",
                    "stitch_topology",
                    "score_coupled_images",
                    "anonymous_pattern",
                )
            ),
        },
    }
    truth = cohort(paired, refs)
    matched_ranks = pairs(root, src["full_incidence"][1], truth)
    rows = []
    for j, (u, v) in enumerate(matched_ranks[:2] if first else matched_ranks):
        for i, p in ((u, v), (v, u)):
            rows.append(generate(ctx, root, src, i, truth[i - 1], i == u, p, j < 2))
        if first or (j + 1) % 5 == 0:
            print("drawn pairs", j + 1, flush=True)
    if not first and sum(r["owners"].get("witness") is not None for r in rows) != 40:
        raise ValueError("Wrong coverage")
    store_rows(root / "exact_witness", stamp, rows, first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior",
        "trained",
        "root",
        "paired",
        "refs",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
