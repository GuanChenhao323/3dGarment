"""Check graph recovery, address ancestry and serial capacity independently of generation."""

import argparse
import json
from itertools import islice
from pathlib import Path

from anonymous_pattern import supervision
from audit_prefix_addresses import capacity
from audit_sewn_order import sewn
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_panel_paths import MODES, arcs, sources
from predict_stitch_program import digest, record_json
from probe_opening_bits import canonical
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_live_address import cohorts
from seam_fragments import signature
from stitch_topology import contour_key, structure

from sewable.gen.train import target_of


def measure(graph):
    deg, masks = capacity(graph)
    return {
        "exact": contour_key(*graph),
        "oriented": sewn(graph, True),
        "masks": masks,
        "degrees": deg,
        "both": (len(graph[0]), len(graph[1])),
    }


def evaluate(obj, raw, z, old):
    truth = measure(structure(obj))
    t = bytes(
        canonical(supervision({**obj, "relations": [0] * len(obj["stitches"])})[1])
    )
    cache = {}

    def score(a):
        k = bytes(canonical(a))
        if k not in cache:
            m = measure(shape(a))
            cache[k] = {j: int(m[j] == truth[j]) for j in truth}
            cache[k]["serial"] = int(k == t)
        return cache[k]

    base = [score(a) for _, a in raw]
    if any(old[k] != base[0][k] for k in ("exact", "oriented")):
        raise ValueError("Different Native control")
    out = {}
    prior = {bytes(canonical(a)) for _, a in raw}
    for mode in ("base", *MODES):
        cand = z["paths"].get(mode, [])
        j = z["picks"].get(mode, -1)
        scores = [raw[0][0], *[r["native"] for r in cand]]
        if j != max(range(len(scores)), key=scores.__getitem__) - 1:
            raise ValueError("Changed selection")
        reachable = int(t in prior)
        extra = []
        if mode != "base":
            bank = {e for _, a in raw for e in arcs(canonical(a), mode)}
            reachable = int(all(e in bank for e in arcs(t, mode)))
            unique = set()
            for r in cand:
                a = bytes(canonical(r["actions"]))
                if (
                    a in prior
                    or a in unique
                    or any(e not in bank for e in arcs(a, mode))
                ):
                    raise ValueError("Invalid panel path")
                unique.add(a)
                extra.append(score(a))
        row = {"added": len(extra), "changed": int(j >= 0), "reachable": reachable}
        chosen = base[0] if j < 0 else extra[j]
        for k, v in chosen.items():
            before = base[0][k]
            row[k] = v
            row["gain_" + k] = int(v > before)
            row["loss_" + k] = int(v < before)
            row["any_" + k] = max(r[k] for r in base + extra)
            row["new_" + k] = row["any_" + k] - max(r[k] for r in base)
        if row["any_serial"] > reachable:
            raise ValueError("Missing path")
        out[mode] = row
    return out


def run(paired, refs, guide, votes, draw, pred, grade, out, first):
    roots = [guide, votes, draw, pred, grade]
    names = (
        "guide_openings",
        "predict_fragment_votes",
        "draw_fragment_votes",
        "predict_panel_paths",
        "grade_fragment_votes",
    )
    meta, locks = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[3]["paired"] != digest(paired / "paired.json")
        or meta[3]["inputs"] != [digest(p / "all/done.json") for p in roots[:3]]
        or meta[4]["refs"] != digest(refs)
    ):
        raise ValueError("Different data")
    _, pilot = inputs(pred, "first", "predict_panel_paths")
    if len(pilot) != 8 or any(locks[3][f] != h for f, h in pilot.items()):
        raise ValueError("Different pilot")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[3]["helpers"],
                **signature(
                    (
                        *names,
                        "stitch_topology",
                        "audit_sewn_order",
                        "audit_prefix_addresses",
                        "score_live_address",
                        "score_coupled_images",
                        "score_anonymous_beam",
                    )
                ),
            },
            "refs": digest(refs),
            "geometry": digest(paired / "geometry.val.jsonl"),
            "inputs": [digest(p / "all/done.json") for p in roots],
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    pairs = zip(
        cohort(paired, refs), records(paired / "geometry.val.jsonl"), strict=True
    )
    for i, (ref, item) in enumerate(islice(pairs, 8) if first else pairs, 1):
        f = f"case_{i:03d}.json"
        g, v, d, z, b = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        hh = [h[f] for h in locks]
        if z["input"] != hh[:3] or b["input"][0] != hh[2]:
            raise ValueError("Different designs")
        obj = json.loads(target_of(item))
        if item["garment_id"] != ref["garment_id"] or structure(obj) != structure(
            json.loads(ref["geometry_text"])
        ):
            raise ValueError("Changed reference geometry")
        results = evaluate(
            obj,
            sources(g, v, d),
            z,
            b["scores"]["native_merged"],
        )
        row = {
            "source": stamp,
            "rank": i,
            "input": hh,
            "values": results,
            **{k: b[k] for k in ("unseen", "novel", "population")},
        }
        record_json(out / f, row)
        files[f] = digest(out / f)
        rows.append(row)
        if i % 50 == 0:
            print(i, flush=True)
    if len(rows) != (8 if first else 500):
        raise ValueError("Missing designs")
    table = []
    for tag, group in [("pilot", rows)] if first else cohorts(rows):
        for m, data in rows[0]["values"].items():
            table.append(
                {
                    "support": tag,
                    "method": m,
                    "n": len(group),
                    **{k: sum(r["values"][m][k] for r in group) for k in data},
                }
            )
    finish(out, "first" if first else "all", files, {"paths.csv": table})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "guide", "votes", "draw", "pred", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
