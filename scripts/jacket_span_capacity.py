"""Minimum extra boundary edges to represent a previously sealed gap graph."""

import argparse
from itertools import permutations
from pathlib import Path

from compare_vertex_transfer import inputs
from decode_jacket_headers import ARMS, folder
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_jacket_headers import streams
from jacket_edge_roles import gaps
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from stitch_topology import decoded

from sewable.core.pattern import Pattern


def minimum(graph):
    """Count sewn edges and nonempty free runs, including runs across the origin."""
    sizes, links = graph
    used = {a for u, v, _ in links for a in (u, v)}
    counts = []
    for k, n in sizes.items():
        sewn = sum((k, i) in used for i in range(n))
        runs = sum((k, i) not in used and (k, (i - 1) % n) in used for i in range(n))
        if not sewn or not runs:
            raise ValueError("Require sewn and free intervals on every panel")
        counts.append(sewn + runs)
    return sorted(counts)


def deficit(sizes, required):
    # At this scale exhaustive assignment is cheap. Any excess fits into free runs.
    if len(sizes) != 3 or len(required) != 3:
        raise ValueError("Three panels required")
    return min(
        sum(max(0, b - a) for a, b in zip(sizes, perm, strict=True))
        for perm in permutations(required)
    )


def requirements(src):
    _, files = inputs(src, "all", "measure_panel_surgery")
    profiles = set()
    n = 0
    for i in range(1, 656):
        row = checked(src, files, i)
        for x in row["trials"]:
            if row["clean"] and x["state"] == "ok" and x["directed"]:
                graph = decoded(Pattern.from_json(x["drawing"]))
                profiles.add((gaps(graph), tuple(minimum(graph))))
                n += 1
    if n != 191 or len(profiles) != 1:
        raise ValueError("No unique target")
    return profiles.pop()[1]


def run(root):
    d = folder(root)
    out = d / "capacity"
    req = requirements(d / "surgery")
    cases, data = streams(root)
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "surgery": digest(d / "surgery/all/done.json"),
            "decoded": digest(d / "decoded.json"),
            "required": list(req),
            "helpers": signature(
                (
                    "grade_jacket_headers",
                    "decode_jacket_headers",
                    "jacket_edge_roles",
                    "stitch_topology",
                    "measure_panel_surgery",
                    "score_stitch_program",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    saved = {}
    counts = {arm: [] for arm in ARMS}
    for j, (c, items) in enumerate(zip(cases, data, strict=True), 1):
        row = {"source": h, "rank": j, "external": c["rank"], "results": {}}
        for arm in ARMS:
            p, _, _ = parse_output(items[arm + "_both"]["text"], arm)
            sizes = sorted(decoded(p)[0].values())
            need = deficit(sizes, req)
            counts[arm].append(need)
            row["results"][arm] = {"sizes": sizes, "need": need}
        name = f"case_{j:03d}.json"
        record_json(out / name, row)
        saved[name] = digest(out / name)
    scores = [
        {
            "support": "all",
            "method": k,
            "n": len(v),
            "small": req[0],
            "middle": req[1],
            "large": req[2],
            "feasible": v.count(0),
            "one": v.count(1),
            "two": v.count(2),
            "more": sum(i > 2 for i in v),
            "total": sum(v),
        }
        for k, v in counts.items()
    ]
    finish(out, "all", saved, {"scores.csv": scores})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
