"""Reference-only panel and seam feasibility on sealed autonomous proposals."""

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_prefix_addresses import capacity
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_guided_openings import ALL
from score_live_address import cohorts
from seam_fragments import signature
from stitch_topology import contour_key, structure


def layout(graph):
    degrees, masks = capacity(graph)
    return {
        "masks": masks,
        "degrees": degrees,
        "sizes": sorted(map(len, masks)),
        "profiles": sorted((len(v), sum(v)) for v in masks),
    }


def bounds(paths, t):
    # Crossing candidates never duplicates available copies of a panel type.
    z = {}
    for k, want in t.items():
        z[k] = int(any(p[k] == want for p in paths))
        counts = Counter()
        for p in paths:
            counts |= Counter(p[k])
        z["mix_" + k] = int(Counter(want) <= counts)
    z["panels"] = int(any(len(p["sizes"]) == len(t["sizes"]) for p in paths))
    z["same_budget"] = int(
        any(
            len(p["sizes"]) == len(t["sizes"])
            and sum(p["degrees"]) == sum(t["degrees"])
            for p in paths
        )
    )
    z["valid"] = int(bool(paths))
    return z


def measure(target, x, y, v, s):
    t = layout(target)
    key = contour_key(*target)
    cache = {}

    def one(a, r):
        idx = bytes(a)
        if idx not in cache:
            graph = shape(a)
            cache[idx] = (layout(graph), int(contour_key(*graph) == key))
        p, exact = cache[idx]
        if exact != r["exact"] or p["masks"] == t["masks"] and not r.get("rings", 1):
            raise ValueError("Changed graph")
        return p, exact

    beams = {}
    for m in ALL:
        beams[m] = [
            one(a["actions"], r)
            for a, r in zip(x[m]["beam"], y[m]["individual"], strict=True)
        ]
    extra = [
        one(a["actions"], r)
        for a, r in zip(
            v["extra"]["conditional"],
            s["results"]["conditional"]["individual"],
            strict=True,
        )
    ]
    blind = beams["plain"]
    j = x["plain"]["picks"]["mean"]
    groups = {
        "selected": ([blind[j]] if blind else []),
        "beam": blind,
        "guided": [q for beam in beams.values() for q in beam],
        "expanded": blind + extra,
    }
    result = {}
    for m, paths in groups.items():
        b = bounds([p for p, _ in paths], t)
        b["exact"] = int(any(q for _, q in paths))
        if (
            not b["exact"]
            <= b["masks"]
            <= b["profiles"]
            <= min(b["sizes"], b["degrees"])
            or not b["degrees"] <= b["same_budget"] <= b["panels"] <= b["valid"]
        ):
            raise ValueError("Impossible counts")
        result[m] = b
    for m, k in (("selected", "mean"), ("beam", "any")):
        for a, b in (
            ("exact", "exact"),
            ("masks", "rings"),
            ("degrees", "degrees"),
            ("same_budget", "both"),
        ):
            if result[m][a] != y["plain"][k][b]:
                raise ValueError("Different original beam")
    return result


def run(paired, refs, guide, score, votes, grade, out, first):
    roots = [guide, score, votes, grade]
    names = (
        "guide_openings",
        "score_guided_openings",
        "predict_fragment_votes",
        "score_fragment_votes",
    )
    meta, locks = zip(
        *(inputs(p, "all", m) for p, m in zip(roots, names, strict=True)), strict=True
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[1]["refs"] != digest(refs)
        or meta[3]["refs"] != meta[1]["refs"]
        or meta[2]["paired"] != digest(paired / "paired.json")
        or meta[2]["guide"] != digest(guide / "all/done.json")
        or meta[3]["pred"] != digest(votes / "all/done.json")
    ):
        raise ValueError("Inconsistent inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    *names,
                    "audit_prefix_addresses",
                    "score_live_address",
                    "stitch_topology",
                    "score_anonymous_beam",
                    "score_coupled_images",
                )
            ),
            "inputs": [digest(p / "all/done.json") for p in roots],
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        x, y, v, s = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        if (
            y["input"] != locks[0][f]
            or v["guide"] != y["input"]
            or s["input"] != locks[2][f]
        ):
            raise ValueError("Changed pairing")
        metrics = measure(structure(json.loads(ref["geometry_text"])), x, y, v, s)
        row = {
            "rank": i,
            "source": stamp,
            "input": [h[f] for h in locks],
            "values": metrics,
            **{k: y[k] for k in ("unseen", "novel", "population")},
        }
        record_json(out / f, row)
        files[f] = digest(out / f)
        rows.append(row)
        if i % 100 == 0:
            print(i, flush=True)
    table = []
    for tag, g in [("pilot", rows)] if first else cohorts(rows):
        for m, a in rows[0]["values"].items():
            table.append(
                {
                    "support": tag,
                    "method": m,
                    "n": len(g),
                    **{k: sum(r["values"][m][k] for r in g) for k in a},
                }
            )
    finish(out, "first" if first else "all", files, {"capacity.csv": table})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "guide", "score", "votes", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
