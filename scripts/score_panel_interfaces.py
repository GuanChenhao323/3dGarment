"""Verify fragment ancestry and exterior stitching, then evaluate blind panel proposals."""

import argparse
import json
from itertools import islice
from pathlib import Path

from anonymous_pattern import CLOSE, END, NEXT, OPEN, supervision
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from panel_interfaces import MODES
from predict_panel_paths import sources
from predict_stitch_program import digest, record_json
from probe_opening_bits import canonical
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_live_address import cohorts
from score_panel_paths import measure
from seam_fragments import signature
from stitch_topology import structure

from sewable.gen.train import target_of


def address(t):
    live = []
    seams = {}
    bounds = [0]
    for i, x in enumerate(t):
        if x in (NEXT, END):
            bounds.append(i + 1)
        elif x >= CLOSE:
            j = live.pop(-1 - (x - CLOSE))
            seams[j] = i
            seams[i] = j
        elif x >= OPEN:
            live.append(i)
    if live or bounds[-1] != len(t):
        raise ValueError("Unclosed path")
    return bounds, seams


def witness(raw, indices, r, mode):
    h, i, j = r["host"]
    d, u, v = r["donor"]
    hseq = raw[h][1]
    dseq = raw[d][1]
    lnk, hmap = indices[h]
    src, dmap = indices[d]
    new = r["actions"]
    idx, nmap = address(new)
    a, b = lnk[i], lnk[j]
    c, f = src[u], src[v]
    end = a + f - c
    if not (
        0 < j - i <= 5
        and 0 < v - u <= 5
        and (i == 0) == (u == 0)
        and (b == len(hseq)) == (f == len(dseq))
        and new[:a] == hseq[:a]
        and new[end:] == hseq[b:]
        and idx[i] == a
        and idx[i + v - u] == end
    ):
        raise ValueError("Invalid exterior")

    def outside(pos):
        return pos if pos < a else pos + end - b

    # Internal and external bindings are independently recovered from the three token streams.
    hports = [[], []]
    nports = [[], []]
    for k in range(len(hseq)):
        mate = hmap.get(k)
        if a <= k < b:
            if mate is not None and not a <= mate < b:
                hports[int(mate >= b)].append(outside(mate))
        elif (
            mate is not None
            and not a <= mate < b
            and nmap.get(outside(k)) != outside(mate)
        ):
            raise ValueError("Missing or rewired exterior stitch")
    retargeted = 0
    for k in range(c, f):
        x = a + k - c
        mate = dmap.get(k)
        if dseq[k] < CLOSE and new[x] != dseq[k]:
            raise ValueError("Changed donor symbol")
        if mate is None:
            if x in nmap:
                raise ValueError("Occupied free edge")
        elif c <= mate < f:
            if nmap[x] != a + mate - c:
                raise ValueError("Rewired interior")
        else:
            y = nmap[x]
            if (
                a <= y < end
                or (mate < c) != (y < a)
                or (dseq[min(k, mate)] - OPEN) % 2 != (new[min(x, y)] - OPEN) % 2
            ):
                raise ValueError("Wrong orientation or direction")
            nports[int(y >= end)].append(y)
            retargeted += int(new[x] != dseq[k])
    if nports != hports or not any(nports):
        raise ValueError("Changed interface")
    if mode == "locked" and (i != u or j != v or retargeted):
        raise ValueError("Invalid locked substitution")
    return (
        int(j - i != v - u),
        int(retargeted > 0),
        int(any(k < a and other >= b for k, other in hmap.items())),
    )


def evaluate(obj, raw, z, prior):
    truth = measure(structure(obj))
    target = bytes(
        canonical(supervision({**obj, "relations": [0] * len(obj["stitches"])})[1])
    )
    old = {bytes(canonical(a)) for _, a in raw}
    cache = {}

    def score(a):
        key = bytes(canonical(a))
        if key not in cache:
            m = measure(shape(a))
            cache[key] = {j: int(m[j] == truth[j]) for j in truth}
            cache[key]["serial"] = int(key == target)
        return cache[key]

    initial = score(raw[0][1])
    baseline = prior["values"]["base"]
    if any(baseline[k] != v for k, v in initial.items()):
        raise ValueError("Original winner changed")
    indices = [address(a) for _, a in raw]
    out = {}
    for mode in ("base", *MODES):
        paths = z["paths"].get(mode, [])
        j = z["picks"].get(mode, -1)
        weights = [raw[0][0], *[r["native"] for r in paths]]
        if j != max(range(len(weights)), key=weights.__getitem__) - 1:
            raise ValueError("Unexpected choice")
        distinct = set(old)
        extra = []
        evidence = []
        for r in paths:
            a = r["actions"]
            key = bytes(canonical(a))
            if key in distinct:
                raise ValueError("Duplicate candidate")
            distinct.add(key)
            evidence.append(witness(raw, indices, r, mode))
            extra.append(score(a))
        row = {"added": len(paths), "changed": int(j >= 0)}
        for l, name in enumerate(("resize", "rebound", "bypass")):
            row[name] = sum(e[l] for e in evidence)
            row["picked_" + name] = evidence[j][l] if j >= 0 else 0
        chosen = initial if j < 0 else extra[j]
        for k, v in chosen.items():
            row[k] = v
            row["gain_" + k] = int(v > initial[k])
            row["loss_" + k] = int(v < initial[k])
            row["any_" + k] = max([baseline["any_" + k], *[r[k] for r in extra]])
            row["new_" + k] = row["any_" + k] - baseline["any_" + k]
        chain = (
            [row["exact"]]
            + [row["any_" + k] for k in ("exact", "masks", "degrees", "both")]
            + [1]
        )
        for name, x, y in zip(
            ("rank_miss", "partners", "positions", "degree_list", "counts"),
            chain[:-1],
            chain[1:],
            strict=True,
        ):
            if y < x:
                raise ValueError("Non-nested feasibility")
            row["miss_" + name] = y - x
        out[mode] = row
    return out


def run(paired, refs, guide, votes, draw, pred, grade, previous, out, first):
    roots = [guide, votes, draw, pred, grade, previous]
    names = (
        "guide_openings",
        "predict_fragment_votes",
        "draw_fragment_votes",
        "predict_panel_interfaces",
        "grade_fragment_votes",
        "score_panel_paths",
    )
    meta, locks = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[3]["paired"] != digest(paired / "paired.json")
        or meta[3]["inputs"] != [digest(p / "all/done.json") for p in roots[:3]]
        or not meta[5]["refs"] == meta[4]["refs"] == digest(refs)
        or meta[5]["inputs"][:3] != meta[3]["inputs"]
    ):
        raise ValueError("Different data")
    _, pilot = inputs(pred, "first", "predict_panel_interfaces")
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
                        "predict_panel_paths",
                        "panel_interfaces",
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
        g, v, d, z, b, q = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        hh = [h[f] for h in locks]
        if (
            q["input"][:3] != hh[:3]
            or q["input"][4] != hh[4]
            or z["input"] != hh[:3]
            or b["input"][0] != hh[2]
        ):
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
            q,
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
    for k in (
        "paired",
        "refs",
        "guide",
        "votes",
        "draw",
        "pred",
        "grade",
        "previous",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
