"""Post-selection upper bounds for a single interface-preserving replacement."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from anonymous_pattern import END, LIMIT, MAX_LIVE, NEXT, OPEN, context
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from panel_interfaces import HOSTS, canonical, pieces, replace
from predict_panel_paths import sources
from predict_stitch_program import digest, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_live_address import cohorts
from score_panel_interfaces import address, witness
from score_panel_paths import measure
from seam_fragments import signature
from stitch_topology import structure

LEVELS = ("both", "degrees", "masks", "exact")


def rings(seq):
    lo = 0
    masks = []
    for i, k in enumerate(seq):
        if k in (NEXT, END):
            w = tuple(int(t >= OPEN) for t in seq[lo:i])
            masks.append(min(w[j:] + w[:j] for j in range(len(w))))
            lo = i + 1
    return masks


def sweep(raw, truth, base):
    unique = {}
    for i, (_, a) in enumerate(raw):
        unique.setdefault(bytes(canonical(a)), (i, bytes(a)))
    indices = [address(a) for _, a in raw]
    hosts = []
    bank = defaultdict(dict)
    for i, a in unique.values():
        parts = list(pieces(a))
        masks = rings(a)
        deg = list(map(sum, masks))
        hosts.append((i, a, parts, masks, deg))
        for q in parts:
            block = deg[q.i : q.j]
            key = (q.key("local"), len(block), sum(block))
            bank[key].setdefault(q.norm, (i, q, masks[q.i : q.j], block))
    n, m = truth["both"]
    hits = {k: base["any_" + k] for k in LEVELS}
    proof = {}
    seen = set()
    result = {}
    for mode, group in (("eight", hosts[:HOSTS]), ("all_hosts", hosts[HOSTS:])):
        for i, h, parts, masks, deg in group:
            if hits["exact"]:
                break
            for p in parts:
                outside = deg[: p.i] + deg[p.j :]
                key = (p.key("local"), n - len(outside), 2 * m - sum(outside))
                for j, q, inner, block in bank.get(key, {}).values():
                    if (
                        p.norm == q.norm
                        or len(h) - len(p.word) + len(q.word) > LIMIT
                        or len(p.start) + q.peak > MAX_LIVE
                    ):
                        continue
                    if hits["both"] and sorted(outside + block) != truth["degrees"]:
                        continue
                    if (
                        hits["degrees"]
                        and sorted(masks[: p.i] + inner + masks[p.j :])
                        != truth["masks"]
                    ):
                        continue
                    a = replace(h, p, q, "local")
                    u = bytes(canonical(a))
                    if u in seen or u in unique:
                        continue
                    seen.add(u)
                    context(a)
                    desc = measure(shape(a))
                    if (
                        desc["both"] != truth["both"]
                        or desc["degrees"] != sorted(outside + block)
                        or desc["masks"] != sorted(masks[: p.i] + inner + masks[p.j :])
                    ):
                        raise ValueError("Inconsistent mask filter")
                    for k in LEVELS:
                        if not hits[k] and desc[k] == truth[k]:
                            r = {
                                "host": [i, p.i, p.j],
                                "donor": [j, q.i, q.j],
                                "actions": list(a),
                            }
                            witness(raw, indices, r, "local")
                            proof[k] = {"mode": mode, **r}
                            hits[k] = 1
                    if hits["exact"]:
                        break
                if hits["exact"]:
                    break
        result[mode] = dict(hits)
    return result, proof


def run(paired, refs, guide, votes, draw, grade, prior, out, first):
    roots = [guide, votes, draw, grade, prior]
    names = (
        "guide_openings",
        "predict_fragment_votes",
        "draw_fragment_votes",
        "grade_panel_quota",
        "audit_panel_interfaces",
    )
    metas, h = zip(
        *(inputs(p, "all", m) for p, m in zip(roots, names, strict=True)), strict=True
    )
    links = [digest(p / "all/done.json") for p in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or not metas[3]["refs"] == metas[4]["refs"] == digest(refs)
        or metas[3]["inputs"][:3] != links[:3]
        or metas[3]["inputs"][-1] != links[4]
        or metas[4]["geometry"] != digest(paired / "geometry.val.jsonl")
    ):
        raise ValueError("Mismatched archive")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {**metas[4]["helpers"], **signature(names)},
            "inputs": links,
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        g, v, d, z, a = [checked(p, hh, i) for p, hh in zip(roots, h, strict=True)]
        hashes = [hh[f] for hh in h]
        if z["input"][:3] != hashes[:3] or z["input"][-1] != hashes[4]:
            raise ValueError("Mixed cases")
        truth = measure(structure(json.loads(ref["geometry_text"])))
        scores = z["scores"]
        result, proof = sweep(sources(g, v, d), truth, scores["native_old"])
        if result["eight"]["both"] != a["values"]["local"]["uncapped_both"]:
            raise ValueError("Different attainable counts")
        for m, x in result.items():
            for k in LEVELS:
                low = max(scores["native_" + p]["any_" + k] for p in ("local", "quota"))
                if low > x[k] or x[k] > result["all_hosts"][k]:
                    raise ValueError("Missing feasible proposal")
                x["recovered_" + k] = x[k] * scores["native_quota"]["rescued_both"]
            if not x["exact"] <= x["masks"] <= x["degrees"] <= x["both"]:
                raise ValueError("Non-nested diagnostic")
        row = {
            "rank": i,
            "input": hashes,
            "source": stamp,
            "values": result,
            **{k: z[k] for k in ("unseen", "population", "novel")},
        }
        record_json(out / f, {**row, "proof": proof})
        files[f] = digest(out / f)
        rows.append(row)
        if i % 50 == 0:
            print(i, flush=True)
    if len(rows) != (8 if first else 500):
        raise ValueError("Missing rows")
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
    finish(out, "first" if first else "all", files, {"capacity.csv": table})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "guide", "votes", "draw", "grade", "prior", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
