"""Which blind drawings admit all stitch identities before considering shape?"""

import argparse
import json
from pathlib import Path

import networkx as nx
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_live_address import selected
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import contour_key, structure

FIELDS = ("valid", "count", "degrees", "partners", "ordered", "runs", "exact")
SOURCES = (
    "predict_completed_pairs",
    "read_seam_neighborhoods",
    "score_seam_neighborhoods",
)


def multigraph(seams):
    g = nx.MultiGraph()
    g.add_edges_from((a[0], b[0]) for a, b, _ in seams)
    return g


def sewn(sizes, seams):
    positions = {e for a, b, _ in seams for e in (a, b)}
    used = {}
    refs = {}
    for p, n in sizes.items():
        ring = [(p, i) for i in range(n) if (p, i) in positions]
        if ring:
            used[p] = len(ring)
            refs.update({e: (p, j) for j, e in enumerate(ring)})
    return (
        contour_key(used, [(refs[a], refs[b], f) for a, b, f in seams]) if used else ()
    )


def levels(pred, truth):
    row = dict.fromkeys(FIELDS, 0)
    if pred is None:
        return row
    row["valid"] = 1
    if len(pred[1]) != len(truth[1]) or not truth[1]:
        return row
    row["count"] = 1
    a, b = multigraph(pred[1]), multigraph(truth[1])
    if sorted(dict(a.degree()).values()) != sorted(dict(b.degree()).values()):
        return row
    row["degrees"] = 1
    if not nx.is_isomorphic(a, b):
        return row
    row["partners"] = 1
    if sewn(*pred) != sewn(*truth):
        return row
    row["ordered"] = 1
    row["runs"] = int(contour_key(*pred, True) == contour_key(*truth, True))
    row["exact"] = int(contour_key(*pred) == contour_key(*truth))
    if row["exact"] > row["runs"]:
        raise ValueError("Inconsistent graph tests")
    return row


def assess(ref, p, r, z):
    block = p["plain"]
    chosen = selected(block)
    target = structure(json.loads(ref["geometry_text"]))
    pred = shape(chosen) if chosen is not None else None
    if bool(pred) != bool(r["result"]):
        raise ValueError("Rejection changed")
    if pred and pred[1] != [(tuple(a), tuple(b), f) for a, b, f in r["stitches"]]:
        raise ValueError("Changed seam addresses")
    pick = levels(pred, target)
    beam = [levels(shape(v["actions"]), target) for v in block["beam"]]
    any_ = {k: max((x[k] for x in beam), default=0) for k in FIELDS}
    complete = z["scores"]["excluded"]["neighbor"]["program"]["complete"]
    if (
        any(pick[k] > any_[k] for k in FIELDS)
        or complete > pick["partners"]
        or z["omitted"] != r.get("omitted", -1)
    ):
        raise ValueError("Mismatched grading")
    return {
        "selected": pick,
        "beam": any_,
        "complete": complete,
        "unseen": z["unseen"],
        "new": z["omitted"] == 0,
        "rejected": pred is None,
        "stitch_delta": len(pred[1]) - len(target[1]) if pred else None,
    }


def report(rows):
    out = []
    subsets = {
        "all": rows,
        "unseen_target": [r for r in rows if r["unseen"]],
        "unseen_output": [r for r in rows if r["new"]],
        "both": [r for r in rows if r["new"] and r["unseen"]],
        "complete": [r for r in rows if r["complete"]],
    }
    for tag, rs in subsets.items():
        if not rs:
            continue
        out.append(
            {
                "support": tag,
                "n": len(rs),
                "complete": sum(r["complete"] for r in rs),
                "rejected": sum(r["rejected"] for r in rs),
                "too_many": sum((r["stitch_delta"] or 0) > 0 for r in rs),
                "too_few": sum((r["stitch_delta"] or 0) < 0 for r in rs),
                **{
                    m + "_" + k: sum(r[m][k] for r in rs)
                    for m in ("selected", "beam")
                    for k in FIELDS
                },
            }
        )
    return {"connectivity.csv": out}


def run(paired, refs, roots, out, first):
    meta, locks = zip(
        *(inputs(d, "all", m) for d, m in zip(roots, SOURCES, strict=True)), strict=True
    )
    hashes = [digest(d / "all/done.json") for d in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[0]["paired"] != digest(paired / "paired.json")
        or meta[2]["refs"] != digest(refs)
        or meta[1]["source"][0] != hashes[0]
        or meta[2]["inputs"][-1] != hashes[1]
    ):
        raise ValueError("Unpaired source")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[1]["helpers"],
                **signature((*SOURCES, "score_anonymous_beam", "score_coupled_images")),
            },
            "inputs": hashes,
            "refs": digest(refs),
            "paired": meta[0]["paired"],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "audit_generated_connectivity")[1]
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        seq = [checked(r, h, i) for r, h in zip(roots, locks, strict=True)]
        hh = [h[f] for h in locks]
        if seq[1]["input"][0] != hh[0] or seq[2]["input"][-1] != hh[1]:
            raise ValueError("Crossed rows")
        row = {"rank": i, "source": stamp, "input": hh, **assess(ref, *seq)}
        record_json(out / f, row)
        files[f] = digest(out / f)
        if not first and i <= 8 and files[f] != pilot[f]:
            raise ValueError("Changed pilot")
        rows.append(row)
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paired", type=Path)
    ap.add_argument("refs", type=Path)
    ap.add_argument("roots", type=Path, nargs=len(SOURCES))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
