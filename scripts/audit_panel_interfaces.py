"""Post-hoc native rank and single-replacement feasibility on sealed lists."""

import argparse
import json
from collections import defaultdict
from itertools import islice
from pathlib import Path

from anonymous_pattern import CLOSE, END, LIMIT, MAX_LIVE, NEXT, supervision
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from panel_interfaces import HOSTS, MODES, pieces, replace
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


def reachable(raw, target, truth, prior):
    """Recover serial and count feasibility without native scoring or a list cap."""
    unique = {}
    for _, a in raw:
        unique.setdefault(bytes(canonical(a)), bytes(a))
    parts = {w: list(pieces(w)) for w in unique.values()}
    result = {}
    for m in ("base", *MODES):
        serial = target in unique
        both = any(counts(w) == truth for w in parts)
        if m != "base" and not (serial and both):
            bank = defaultdict(dict)
            for seq in parts.values():
                for q in seq:
                    bank[q.key(m)].setdefault(q.norm, q)
            for h, cuts in islice(parts.items(), HOSTS):
                hc = counts(h)
                for p in cuts:
                    pc = counts(p.word)
                    for q in bank[p.key(m)].values():
                        if (
                            p.norm == q.norm
                            or len(p.start) + q.peak > MAX_LIVE
                            or len(h) - len(p.word) + len(q.word) > LIMIT
                        ):
                            continue
                        qc = counts(q.word)
                        if (hc[0] - pc[0] + qc[0], hc[1] - pc[1] + qc[1]) != truth:
                            continue
                        both = True
                        if (
                            len(h) - len(p.word) + len(q.word) == len(target)
                            and bytes(canonical(replace(h, p, q, m))) == target
                        ):
                            serial = True
                            break
                    if serial:
                        break
                if serial:
                    break
        if (
            serial > both
            or int(serial) < prior[m]["any_serial"]
            or int(both) < prior[m]["any_both"]
        ):
            raise ValueError("Lost a feasible assembly")
        result[m] = {"uncapped_serial": int(serial), "uncapped_both": int(both)}
    return result


def counts(t):
    return (t.count(NEXT) + t.count(END), sum(k >= CLOSE for k in t))


def evaluate(obj, raw, z, prior):
    truth = measure(structure(obj))
    target = bytes(
        canonical(supervision({**obj, "relations": [0] * len(obj["stitches"])})[1])
    )
    out = reachable(raw, target, truth["both"], prior["values"])
    cache = {}
    for m, r in out.items():
        merged = raw + [(p["native"], p["actions"]) for p in z["paths"].get(m, [])]
        ordered = {}
        for _, a in sorted(merged, key=lambda p: -p[0]):
            key = bytes(canonical(a))
            if key not in cache:
                cache[key] = measure(shape(a))
            ordered[key] = cache[key]
        row = prior["values"][m]
        for k in ("exact", "oriented"):
            j = next(
                (i for i, v in enumerate(ordered.values(), 1) if v[k] == truth[k]), 0
            )
            if (j == 1) != row[k] or bool(j) != row["any_" + k]:
                raise ValueError("Wrong top choice or list")
            for cutoff in (1, 2, 4, 8, 16, 32, 64):
                r[f"{k}_top{cutoff}"] = int(0 < j <= cutoff)
            r["any_" + k] = int(j > 0)
            r["new_" + k] = row["new_" + k]
            r["new_" + k + "_top8"] = row["new_" + k] * int(0 < j <= 8)
        for k in ("serial", "both"):
            r["any_" + k] = row["any_" + k]
            r["pruned_" + k] = r["uncapped_" + k] - row["any_" + k]
    return out


def run(paired, refs, guide, votes, draw, pred, grade, previous, control, out, first):
    roots = [guide, votes, draw, pred, grade, previous, control]
    names = (
        "guide_openings",
        "predict_fragment_votes",
        "draw_fragment_votes",
        "predict_panel_interfaces",
        "grade_fragment_votes",
        "score_panel_interfaces",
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
        or meta[5]["inputs"]
        != [digest(p / "all/done.json") for p in [*roots[:5], control]]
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
                        "score_panel_paths",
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
        g, v, d, z, b, q, _ = [
            checked(p, h, i) for p, h in zip(roots, locks, strict=True)
        ]
        hh = [h[f] for h in locks]
        if (
            q["input"] != [*hh[:5], hh[6]]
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
    finish(out, "first" if first else "all", files, {"ranking.csv": table})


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
        "control",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
