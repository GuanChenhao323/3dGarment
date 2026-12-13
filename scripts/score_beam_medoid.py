"""Score frozen beam decisions against target structures after blind selection."""

import argparse
import json
from pathlib import Path

from audit_sewn_order import LEVELS, levels
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from seam_fragments import signature
from select_beam_medoid import ARMS, select
from stitch_topology import structure

ROOTS = (
    "predict_completed_pairs",
    "audit_generated_connectivity",
    "select_beam_medoid",
)


def score(ref, b, g, v):
    block = b["plain"]
    if select(block) != {k: v[k] for k in ("picks", "support")}:
        raise ValueError("Prediction drift")
    target = structure(json.loads(ref["geometry_text"]))
    cache = {}
    stats = {}
    for m in ARMS:
        i = v["picks"][m]
        if i not in cache:
            data = shape(block["beam"][i]["actions"]) if i is not None else None
            cache[i] = levels(data, target)
        stats[m] = {**cache[i], "changed": int(i != v["picks"]["mean"])}
    if any(
        stats["mean"][k] != g["selected"][old]
        for k, old in (("valid", "valid"), ("exact", "exact"), ("collapsed", "runs"))
    ):
        raise ValueError("Replayed initial selection changed")
    if any(stats[m]["exact"] > g["beam"]["exact"] for m in ARMS):
        raise ValueError("Hit outside beam")
    return stats


def report(rows):
    table = []
    for tag, seq in (("all", rows), ("unseen", [r for r in rows if r["unseen"]])):
        for m in ARMS:
            for k in LEVELS:
                delta = [r["scores"][m][k] - r["scores"]["mean"][k] for r in seq]
                table.append(
                    {
                        "support": tag,
                        "method": m,
                        "metric": k,
                        "n": len(seq),
                        "changed": sum(r["scores"][m]["changed"] for r in seq),
                        "hits": sum(r["scores"][m][k] for r in seq),
                        "gains": delta.count(1),
                        "losses": delta.count(-1),
                    }
                )
    return {"moves.csv": table}


def run(paired, refs, roots, out, first):
    meta, h = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, ROOTS, strict=True)), strict=True
    )
    hashes = [digest(d / "all/done.json") for d in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[2]["input"] != hashes[0]
        or meta[1]["inputs"][0] != hashes[0]
        or meta[1]["refs"] != digest(refs)
        or meta[2]["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Mixed studies")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[1]["helpers"],
                **meta[2]["helpers"],
                **signature((*ROOTS, "audit_sewn_order", "stitch_topology")),
            },
            "inputs": hashes,
            "paired": meta[2]["paired"],
            "refs": meta[1]["refs"],
        },
    )
    pilot = {} if first else inputs(out, "first", "score_beam_medoid")[1]
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        hh = [v[f] for v in h]
        b, g, v = [checked(p, t, i) for p, t in zip(roots, h, strict=True)]
        if v["input"] != hh[0] or g["input"][0] != hh[0]:
            raise ValueError("Wrong image")
        row = {
            "rank": i,
            "input": hh,
            "source": stamp,
            "unseen": g["unseen"],
            "scores": score(ref, b, g, v),
        }
        record_json(out / f, row)
        files[f] = digest(out / f)
        if not first and i <= 8 and files[f] != pilot[f]:
            raise ValueError("Pilot changed")
        rows.append(row)
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paired", type=Path)
    ap.add_argument("refs", type=Path)
    ap.add_argument("roots", type=Path, nargs=len(ROOTS))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
