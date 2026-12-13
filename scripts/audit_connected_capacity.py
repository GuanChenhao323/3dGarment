"""Reference-aware support test for assembling unseen contours from connected fragments."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from connected_seam_cuts import cuts, piece, verify
from direct_gather_mode import finish
from draw_port_stream import checked
from index_connected_panels import SCOPES, catalog, decode_tables, key
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import contour_key, structure


class Inventory:
    def __init__(self, db):
        self.tables = decode_tables(db)
        self.whole = {x: i for i, x in enumerate(self.tables)}
        self.observed = {tuple(x) for x in db["train"]}
        self.pool = {}
        self.cache = {}
        for idx, records in enumerate(db["cuts"]):
            for a, b, u, v, _ in records:
                self.pool.setdefault(a, (idx, u))
                self.pool.setdefault(b, (idx, v))

    def source(self, w):
        i, u = w
        return piece(self.tables[i], u)[0]

    def component(self, target):
        if target in self.whole:
            return {"width": 0, "index": self.whole[target]}
        if target in self.cache:
            return self.cache[target]
        minimum = 5
        selected = {}
        halves = set()
        counts = [0] * 5
        valid = [0] * 5
        for a, b, perm, _, _ in cuts(target):
            width = len(perm)
            counts[width] += 1
            left = self.pool.get(key(a))
            right = self.pool.get(key(b))
            if left or right:
                halves.add(width)
            if left and right:
                valid[width] += 1
                if width < minimum:
                    minimum = width
                    selected = {"left": left, "right": right, "permutation": perm}
        if minimum < 5:
            verify(
                self.source(selected["left"]),
                self.source(selected["right"]),
                selected["permutation"],
                target,
            )
        info = {
            "width": minimum,
            "available_half": sorted(halves),
            "counts": counts,
            "valid": valid,
            **selected,
        }
        self.cache[target] = info
        return info

    def assess(self, graph, scope):
        components = contour_key(*graph, collapse=scope == "runs")
        seen = tuple(self.whole.get(t, -1) for t in components) in self.observed
        sources = [self.component(t) for t in components]
        widths = [x["width"] for x in sources]
        if seen and any(widths):
            raise ValueError("Missing training component")
        return {
            "seen": int(seen),
            "parts": sources,
            "width": max(widths),
            "single": int(len(sources) == 1),
            "count": sum(bool(w) for w in widths),
            "one_side": int(
                all(x["width"] == 0 or x["available_half"] for x in sources)
            ),
        }


def report(rows):
    records = []
    for scope in SCOPES:
        subsets = {
            "total": rows,
            "unseen": [r for r in rows if not r[scope]["seen"]],
            "unseen_output": [r for r in rows if r["new"]],
            "both": [r for r in rows if r["new"] and not r[scope]["seen"]],
        }
        for tag, seq in subsets.items():
            if not seq:
                continue
            z = [r[scope] for r in seq]
            records.append(
                {
                    "support": tag,
                    "scope": scope,
                    "n": len(z),
                    "single": sum(v["single"] for v in z),
                    "seen": sum(v["seen"] for v in z),
                    **{
                        "upto" + str(k): sum(v["width"] <= k for v in z)
                        for k in range(5)
                    },
                    "one_side": sum(v["one_side"] for v in z),
                    "multiple": sum(v["count"] > 1 and v["width"] <= 4 for v in z),
                    "beam": sum(r["beam"][scope] for r in seq),
                    "either": sum(
                        r["beam"][scope] or r[scope]["width"] <= 4 for r in seq
                    ),
                }
            )
    return {"capacity.csv": records}


def run(paired, refs, inventory, connectivity, out, first):
    meta, store = catalog(inventory, "all")
    cfg, h = inputs(connectivity, "all", "audit_generated_connectivity")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or cfg["paired"] != meta["paired"]
        or cfg["paired"] != digest(paired / "paired.json")
        or cfg["refs"] != digest(refs)
    ):
        raise ValueError("Unpaired sources")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta["helpers"],
                **signature(
                    (
                        "index_connected_panels",
                        "audit_generated_connectivity",
                        "score_coupled_images",
                    )
                ),
            },
            "inputs": [digest(d / "all/done.json") for d in (inventory, connectivity)],
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    idx = {k: Inventory(store[k]) for k in SCOPES}
    pilot = {} if first else inputs(out, "first", "audit_connected_capacity")[1]
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        control = checked(connectivity, h, i)
        graph = structure(json.loads(ref["geometry_text"]))
        row = {
            "source": stamp,
            "rank": i,
            "input": h[f],
            "beam": control["beam"],
            "new": control["new"],
            **{k: v.assess(graph, k) for k, v in idx.items()},
        }
        if (
            bool(row["exact"]["seen"]) == bool(control["unseen"])
            or row["exact"]["seen"] > row["runs"]["seen"]
        ):
            raise ValueError("Changed graph support")
        record_json(out / f, json.loads(json.dumps(row)))
        files[f] = digest(out / f)
        if not first and i <= 8 and files[f] != pilot[f]:
            raise ValueError("Changed pilot")
        rows.append(row)
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "inventory", "connectivity", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
