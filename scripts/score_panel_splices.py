"""Compare sealed panel recombinations with frozen image beams using the cyclic graph metric."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from anonymous_pattern import supervision
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_panel_splices import cuts
from predict_stitch_program import digest, read, record_json
from probe_opening_bits import canonical
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_live_address import cohorts
from score_prefix_beam import compare
from seam_fragments import signature
from stitch_topology import structure

from sewable.gen.train import target_of

FIELDS = ("valid", "stitches", "both", "oriented", "exact")


def support(t, src, train):
    # Both sources must have a proper interior cut. The novel stream cannot be in training.
    target = canonical(t)
    states = dict(cuts(t))
    left = set()
    right = set()
    for j in src:
        s = canonical(train[j])
        for pos, live in cuts(s):
            if states.get(pos) == live and s[:pos] == target[:pos]:
                left.add((pos, j))
            a = len(target) - len(s) + pos
            if states.get(a) == live and s[pos:] == target[a:]:
                right.add((a, j))
    return [
        int(bool(left)),
        int(bool(right)),
        int(any(i == j and a != b for i, a in left for j, b in right)),
    ]


def assess(p, b, t, target, train, known):
    beams = p["beam"]
    src = p["retrieved"]
    if len(set(src)) != 32 or len(beams) > 64:
        raise ValueError("Different budget")
    keys = set()
    cache = {}

    def grade(seq):
        k = tuple(canonical(seq))
        if k not in cache:
            z = compare(shape(seq), target)
            cache[k] = {j: z[j] for j in FIELDS}
        return cache[k]

    for a in beams:
        i, j, u, v = a["left"], a["right"], a["prefix"], a["skip"]
        seq = a["actions"]
        k = tuple(canonical(seq))
        if (
            i == j
            or i not in src
            or j not in src
            or k in known
            or k in keys
            or not np.isfinite(a["score"])
            or dict(cuts(train[i]))[u] != dict(cuts(train[j]))[v]
            or seq != train[i][:u] + train[j][v:]
        ):
            raise ValueError("Invalid splice")
        keys.add(k)
    raw = [grade(z["actions"]) for z in beams]
    order = sorted(range(len(raw)), key=lambda j: -beams[j]["score"])
    ranked = [raw[j] for j in order]
    variants = {
        "retrieve": [grade(train[j]) for j in src[:8]],
        "splice": raw[:8],
        "ranked": ranked[:8],
        "pool": raw,
    }
    scores = {
        k: {m: {j: b[k][m][j] for j in FIELDS} for m in ("mean", "any")}
        for k in ("plain", "open")
    }
    for k, v in variants.items():
        scores[k] = {
            "mean": v[0] if v else dict.fromkeys(FIELDS, 0),
            "any": {j: max((a[j] for a in v), default=0) for j in FIELDS},
        }
    avail = support(t, src, train)
    serial = int(tuple(canonical(t)) in keys)
    if serial and not (avail[2] and scores["pool"]["any"]["exact"]):
        raise ValueError("Missed certificate")
    return {
        "scores": scores,
        "order": order,
        "individual": raw,
        "access": avail,
        "serial": serial,
    }


def report(rows):
    table = []
    availability = []
    groups = [(tag, "all", g, len(g)) for tag, g in cohorts(rows)]
    hard = [r for r in rows if r["unseen"] and r["population"] == "other"]
    new = [r for r in hard if r["novel"]]
    if (len(hard), len(new)) != (93, 54):
        raise ValueError("Cohort mismatch")
    groups.append(("unseen_other", "novel", new, 93))
    for tag, sub, g, n in groups:
        head = {"support": tag, "subset": sub, "n": n, "eligible": len(g)}
        availability.append(
            {
                **head,
                "paths": sum(len(r["order"]) for r in g),
                "prefix": sum(r["access"][0] for r in g),
                "suffix": sum(r["access"][1] for r in g),
                "joined": sum(r["access"][2] for r in g),
                "serial": sum(r["serial"] for r in g),
            }
        )
        for k in g[0]["scores"]:
            for m in ("mean", "any"):
                if k == "pool" and m == "mean":
                    continue
                v = [r["scores"][k][m] for r in g]
                z = {j: sum(a[j] for a in v) for j in FIELDS}
                for j in ("oriented", "exact"):
                    z["extra_" + j] = sum(
                        a[j]
                        and not (
                            r["scores"]["plain"][m][j] or r["scores"]["open"][m][j]
                        )
                        for a, r in zip(v, g, strict=True)
                    )
                table.append({**head, "method": k, "policy": m, **z})
    return {"topology.csv": table, "access.csv": availability}


def run(data, paired, refs, pred, old, out):
    meta, h = inputs(pred, "all", "predict_panel_splices")
    _, pilot = inputs(pred, "first", "predict_panel_splices")
    prev, oh = inputs(old, "all", "score_guided_openings")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta["paired"] != digest(paired / "paired.json")
        or meta["data"] != digest(data / "protocol.json")
        or prev["refs"] != digest(refs)
        or read(data / "protocol.json")["files"]["shapes.npz"]
        != digest(data / "shapes.npz")
        or len(pilot) != 8
        or any(h[k] != v for k, v in pilot.items())
    ):
        raise ValueError("Mixed sources")
    with np.load(data / "shapes.npz", allow_pickle=False) as a:
        t = a["steps"][:, 0]
        offsets = a["offsets"]
    train = [t[i:j].tolist() for i, j in pairwise(offsets)]
    known = {tuple(canonical(s)) for s in train}
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **prev["helpers"],
                **meta["helpers"],
                **signature(
                    (
                        "predict_panel_splices",
                        "score_guided_openings",
                        "score_prefix_beam",
                        "audit_stitch_novelty",
                        "score_live_address",
                    )
                ),
            },
            "pred": digest(pred / "all/done.json"),
            "old": digest(old / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    cases = records(paired / "geometry.val.jsonl")
    for i, (ref, x) in enumerate(zip(cohort(paired, refs), cases, strict=True), 1):
        f = f"case_{i:03d}.json"
        b = checked(old, oh, i)
        p = checked(pred, h, i)
        obj = json.loads(target_of(x))
        target = structure(obj)
        if ref["garment_id"] != x["garment_id"] or target != structure(
            json.loads(ref["geometry_text"])
        ):
            raise ValueError("Different graph")
        t = supervision({**obj, "relations": [0] * len(obj["stitches"])})[1]
        row = {
            "source": stamp,
            "rank": i,
            "input": h[f],
            "base": oh[f],
            **{k: b[k] for k in ("population", "novel", "unseen")},
            **assess(p, b, t, target, train, known),
        }
        record_json(out / f, row)
        rows.append(row)
        files[f] = digest(out / f)
        if i % 100 == 0:
            print(i, flush=True)
    finish(out, "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "paired", "refs", "pred", "old", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
