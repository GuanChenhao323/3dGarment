"""Distinguish a request on the evaluated stitch from changes on other edges."""

import argparse
import json
from pathlib import Path

from compare_visible_repairs import pair
from minimum_seam_radius import individual
from ordered_maps import alternatives
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from seam_reach import floor_error
from witness_obstructions import minimum_counts

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_novel_counts as model
from experiments.structure import image_closure as src
from sewable.gen.stitch_program import compact, expand

SPEC = Path("docs/gather-locations.md")
STUDY = "audit_gather_locations"
ARCHIVES = {
    "draw": model.ARCHIVES["draw"],
    "image_closure/drawings": "fc18b342b683282c67224caef003c6d9eb7d8f14bd00969155cfa68232aa9ce5",
    "image_closure": "ce46a95a324873a31be7bf2f07dd4f5651b181d12824f47be21ee032527294b5",
}
FAMILIES = (*src.FAMILIES, "non_gather")
LOC = ("direct", "adjacent", "other", "indirect", "all")
FIELDS = ("seams", "new", "rescued", "harm")


def location(sizes, links, gathers):
    def ends(a, b):
        return {(k, j) for k, i in (a, b) for j in (i, (i + 1) % sizes[k])}

    vertices = {u for a, b in gathers for u in ends(a, b)}
    result = {}
    for a, b, _ in links:
        k = pair(a, b)
        result[k] = (
            "direct"
            if k in gathers
            else ("adjacent" if vertices & ends(a, b) else "other")
        )
    if not gathers <= result.keys():
        raise ValueError("Bad request")
    return result


def intervals(blocks, n, counts):
    def vector(m):
        z = counts(m)
        half = len(m) // 2
        return [
            half + sign * value
            for k in FAMILIES
            for l in LOC
            for value in z[k, l]
            for sign in (1, -1)
        ]

    v = iter(minimum_counts(blocks, vector))
    return {
        k: {l: {f: [next(v) - n, n - next(v)] for f in FIELDS} for l in LOC}
        for k in FAMILIES
    }


def evaluate(raw, drawings, control, ref):
    item = raw["drawings"][raw["owners"]["joint"]]["entries"]["separate"]
    if item["drawing"] != drawings["predicted"]:
        raise ValueError("Wrong control")
    obj = item["drawing"]["geometry"]
    graph = old.structure(obj)
    target = old.structure(json.loads(ref["geometry_text"]))
    labels = expected(*reference(ref))
    blocks = alternatives(graph, target)
    gathers = {
        pair(tuple(x[1]), tuple(x[2]))
        for x in expand(obj, item["rules"])
        if x[0] == "gather"
    }
    locations = location(*graph, gathers)
    ranges = []
    for arm in ("predicted", "equal"):
        data = drawings[arm]["geometry"]
        if graph != old.structure(data):
            raise ValueError("Changed graph")
        p = parse_output(compact(data), "geometry")[0]
        ranges.append(
            {a: individual(p.edge(a), 10.0)[0] for edge in locations for a in edge}
        )

    def counts(mapping):
        out = {(k, l): [0] * 4 for k in FAMILIES for l in LOC}
        for (a, b), l in locations.items():
            if a not in mapping:
                continue
            k, donor, val, _ = labels[pair(mapping[a], mapping[b])]
            if mapping[b] == donor:
                a, b = b, a
            if mapping[a] != donor:
                raise ValueError("Wrong direction")
            x, y = [
                int(floor_error([k, a, b, val], r[a], r[b]) > 3.000001) for r in ranges
            ]
            for family in [k] if k == "gather" else [k, "non_gather"]:
                for loc in [l, "all"] if l == "direct" else [l, "indirect", "all"]:
                    z = out[family, loc]
                    z[0] += 1
                    z[1] += x * (1 - y)
                    z[2] += y * (1 - x)
                    z[3] += x - y
        return out

    report = intervals(blocks, len(labels), counts)
    for k in src.FAMILIES:
        bound = control["family"][k]["excluded"]
        if (
            report[k]["all"]["harm"] != [-bound["high"], -bound["low"]]
            or report[k]["all"]["seams"] != [control["sizes"][k]] * 2
        ):
            raise ValueError("Family contrast changed")
    return report


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Incomplete population")
    scores = []
    for g in ("all", "unseen", "novel"):
        full = [r for r in rows if g == "all" or r[g]]
        sub = [r["results"] for r in full if r["eligible"]]
        for k in FAMILIES:
            for l in LOC:
                scores.append(
                    {
                        "group": g,
                        "family": k,
                        "location": l,
                        "n": len(full),
                        "eligible": len(sub),
                        **{
                            f + "_" + tag: sum(x[k][l][f][j] for x in sub)
                            for f in FIELDS
                            for j, tag in enumerate(("low", "high"))
                        },
                    }
                )
    return {"gather_locations.csv": scores}


def run(root, paired, refs, published):
    old.private(root)
    truth = old.cohort(paired, refs)
    archives = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "refs": old.digest(refs),
        "paired": old.digest(paired / "paired.json"),
        "helpers": model.signature(
            (
                "ordered_maps",
                "minimum_seam_radius",
                "seam_reach",
                "witness_obstructions",
            )
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Stale protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            b, d, r = [old.checked(p, f, i) for p, f in archives]
            name = f"case_{i:03d}.json"
            if r["input"] != archives[1][1][name]:
                raise ValueError("Wrong drawing")
            row = {k: r[k] for k in ("rank", "eligible", "unseen", "novel")}
            row["input"] = archives[2][1][name]
            if r["eligible"]:
                row["results"] = evaluate(b, d["drawings"], r, truth[i - 1])
            rows.append(row)
            if i % 100 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if part == "all" else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
