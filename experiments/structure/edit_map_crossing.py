"""Cross geometric and named panel choices with geometric and indexed edge assignment."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from check_plan_evidence import render

from experiments.structure import edited_join_transfer as prev
from sewable.eval import metrics
from sewable.gen.stitch_program import compact

height = prev.height
prior = prev.prior
KEYS = ("gg", "ng", "gn", "nn")


def transferred(stitches, lookup, reference):
    out = {}
    for i, s in enumerate(stitches):
        ends = (lookup.get(tuple(s.a)), lookup.get(tuple(s.b)))
        hit = reference.get(frozenset(ends))
        if hit is not None:
            if frozenset(ends) in out:
                raise ValueError("Repeated transfer")
            out[frozenset(ends)] = (i, ends, hit == s.flip)
    return out


def cross(p, gt, plan, links):
    pairs = metrics.match_panels(p, gt)["pairs"]
    geom = {x: y for x, y, _ in pairs}
    # Align the generated identities by the panel order of the archived actions.
    from score_anonymous_beam import shape

    sizes, _ = shape(plan["actions"])
    slots = dict(zip(sizes, plan["slots"], strict=True))
    if set(slots) != set(p.panels) or any(
        len(p.panels[k].edges) != n for k, n in sizes.items()
    ):
        raise ValueError("Changed anonymous panels")
    names = {k: v for k, v in slots.items() if v in gt.panels}
    costs = {y: d for _, y, d in pairs}
    own = {}
    for k, v in names.items():
        a = metrics._PanelGeom(p.panels[k], 2.0, "centroid")
        b = metrics._PanelGeom(gt.panels[v], 2.0, "centroid")
        own[v] = metrics.chamfer_2d(a.samples, b.samples)
    reference = {frozenset((tuple(s.a), tuple(s.b))): s.flip for s in gt.stitches}
    all_maps = {}
    for z, L in (("g", geom), ("n", names)):
        for mode in ("g", "n"):
            lookup = {}
            for a, b in L.items():
                x, y = p.panels[a], gt.panels[b]
                selected = (
                    metrics.match_edges(x, y)
                    if mode == "g"
                    else {i: i for i in range(min(len(x.edges), len(y.edges)))}
                )
                lookup.update({(a, i): (b, j) for i, j in selected.items()})
            all_maps[z + mode] = transferred(p.stitches, lookup, reference)
    _, wrong, _ = prev.archive.address(p, gt, links)
    expected = {}
    for i, l in enumerate(links):
        if l["gt"] is None:
            continue
        x = tuple(map(tuple, l["gt"]))
        expected[frozenset(x)] = (i, x, i not in wrong)
    if all_maps["gg"] != expected:
        raise ValueError("Frozen assignment changed")
    named = {}
    for i, (u, v, flip) in enumerate(prior.ordered.named(plan)[1]):
        k = frozenset((u, v))
        if k in reference:
            named[k] = (i, (u, v), flip == reference[k])
    if all_maps["nn"] != named:
        raise ValueError("Named transfer changed")
    return all_maps, costs, own


def compare(y, maps, geom, names):
    target = {frozenset(e) for e in y}
    panels = {p for e in y for p, _ in e}
    result = {}
    for k, g in maps.items():
        hit = target & g.keys()
        result[k] = (len(hit), sum(g[e][2] for e in hit))

    def mean(d):
        return (
            round(1000 * sum(d[p] for p in sorted(panels)) / len(panels))
            if panels <= d.keys()
            else None
        )

    return len(target), result, mean(geom), mean(names)


def summarize(events):
    scores = []
    split = []
    for mode in prior.MODES:
        for group in ("unseen", "novel"):
            pop = [r for m, g, r in events if m == mode and (group == "unseen" or g)]
            key = {"endpoint": mode, "group": group}
            for k in KEYS:
                z = Counter()
                for n, r, _, _ in pop:
                    z["edits"] += 1
                    z["targets"] += n
                    z["hits"] += r[k][0]
                    z["flip_hits"] += r[k][1]
                    z["full"] += r[k][0] == n
                    z["oriented"] += r[k][1] == n
                    z["gain"] += r[k][0] == n and r["gg"][0] < n
                    z["loss"] += r[k][0] < n and r["gg"][0] == n
                scores.append({**key, "map": k, **z})
            for event in (
                "all",
                "named_only",
                "panel_only_fix",
                "edge_only_fix",
                "either_fix",
                "both_required",
                "geometry_only",
            ):
                v = []
                for n, r, a, b in pop:
                    gg, ng, gn, nn = [r[k][0] == n for k in KEYS]
                    typ = (
                        "both_required",
                        "edge_only_fix",
                        "panel_only_fix",
                        "either_fix",
                    )[2 * int(ng) + int(gn)]
                    if (
                        event == "all"
                        or (nn and not gg and event in ("named_only", typ))
                        or (gg and not nn and event == "geometry_only")
                    ):
                        v.append((a, b))
                good = [(a, b) for a, b in v if a is not None and b is not None]
                split.append(
                    {
                        **key,
                        "event": event,
                        "n": len(v),
                        "cost_pairs": len(good),
                        "no_geometry": sum(a is None for a, b in v),
                        "no_named": sum(b is None for a, b in v),
                        "geometric_um_sum": sum(a for a, b in good),
                        "named_um_sum": sum(b for a, b in good),
                        "over_three": sum(b > a + 3000 for a, b in good),
                    }
                )
    return scores, split


def run(root, paired, refs, source, full, published):
    store = height.store.old
    h = height.draw.timing
    paths = (h.draw.STUDY, height.past.STUDY)
    locks = [
        store.bind(root / k, d)
        for k, d in zip(paths, (h.ARCHIVES[paths[0]], height.old.HISTORY), strict=True)
    ]
    events = []
    for i, a, q, p, ref, g in prior.inputs(root, paired, refs, source, full):
        d, r = [
            store.checked(root / k, idx, i) for k, idx in zip(paths, locks, strict=True)
        ]
        if (
            r["input"][paths[0]] != locks[0][f"case_{i:03d}.json"]
            or d["input"][prior.ask.HEIGHT] != g["input"][prior.ask.HEIGHT]
        ):
            raise ValueError("Input history changed")
        owner = d["owners"]["coupled_image"]
        obj = d["drawings"][owner]["drawing"]["geometry"]
        observed = prev.base.parse_output(compact(obj), "geometry")[0]
        gt, _ = prior.ordered.reference(ref)
        data = cross(observed, gt, p, r["proof"][owner]["initial"]["correspondence"])
        for m, y in prior.evaluate(a, q, p, ref, g)[-1]:
            if y:
                events.append((m, g["novel"], compare(y, *data)))
    scores, split = summarize(events)
    if full:
        with Path("reports/edited_join_maps.csv").open(encoding="ascii") as f:
            for t in csv.DictReader(f):
                by = {
                    r["map"]: r
                    for r in scores
                    if (r["endpoint"], r["group"]) == (t["endpoint"], t["group"])
                }
                if (
                    by["gg"]["oriented"] != int(t["oriented"])
                    or by["gg"]["full"] != int(t["geometry"]) + int(t["both"])
                    or by["nn"]["gain"] != int(t["named"])
                    or by["nn"]["loss"] != int(t["geometry"])
                ):
                    raise ValueError("Crossing mismatch")
    result = {
        "edit_map_scores.csv": render(scores).decode("ascii"),
        "edit_map_costs.csv": render(split).decode("ascii"),
    }
    if published and full:
        for name, v in result.items():
            if Path("reports", name).read_bytes() != v.encode("ascii"):
                raise ValueError("Published crossing drift")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "source"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
