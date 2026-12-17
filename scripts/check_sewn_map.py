"""Check cyclic order, flip and opening locations on the actual independent stitch assignment."""

import argparse
from collections import defaultdict
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from contour_menu import ALL, HASHES
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature

from sewable.gen.stitch_program import compact

MENU = "247d6c32540508408450d23ed2e1c12ae2d2484a2b059c14bd1642955451933e"
STEPS = ("order", "flip", "opening", "subdivision", "preserved")
SOURCES = {
    "contour_menu": "contour_menu",
    "strong_grade": "grade_stronger",
    "covariance_grade": "grade_contour_covariance",
    "contour_covariance": "contour_covariance",
    "contour_witness": "contour_witness",
}


def gaps(src, dst, n, m):
    if not src or len(src) != len(dst) or len(set(dst)) != len(dst):
        raise ValueError("Missing or duplicate port")
    if sorted(range(len(src)), key=src.__getitem__) != list(range(len(src))):
        raise ValueError("Unordered ports")

    def free(a, size):
        return [(b - i - 1) % size for i, b in zip(a, a[1:] + a[:1], strict=True)]

    x, y = free(src, n), free(dst, m)
    return (sum(y) + len(y) == m, [bool(i) for i in x] == [bool(i) for i in y], x == y)


def check(sizes, gt_sizes, stitches, targets, links):
    mapped = {}
    ports = defaultdict(list)
    flip_bad = 0
    seen = set()
    for i, ((a, b, flip), link) in enumerate(zip(stitches, links, strict=True)):
        if link["stitch"] != i or link["source"] != "gt_match":
            raise ValueError("Incomplete seam assignment")
        ga, gb = map(tuple, link["gt"])
        key = tuple(sorted((ga, gb)))
        if key in seen or key not in targets:
            raise ValueError("Unknown or repeated target")
        seen.add(key)
        flip_bad += int(flip != targets[key])
        for (p, j), (q, k) in ((a, ga), (b, gb)):
            if mapped.setdefault(p, q) != q or not (
                0 <= j < sizes[p] and 0 <= k < gt_sizes[q]
            ):
                raise ValueError("Inconsistent panel assignment")
            ports[p].append((j, k))
    if len(seen) != len(targets) or len(set(mapped.values())) != len(mapped):
        raise ValueError("Wrong cardinality")
    order = opening = split = True
    for p, q in mapped.items():
        a, b = zip(*sorted(ports[p]), strict=True)
        u, v, w = gaps(a, b, sizes[p], gt_sizes[q])
        order &= u
        opening &= v
        split &= w
    isolated = sorted(sizes[p] for p in set(sizes) - mapped.keys())
    other = sorted(gt_sizes[q] for q in set(gt_sizes) - set(mapped.values()))
    if len(isolated) != len(other):
        raise ValueError("Different isolated panel counts")
    flags = [order, not flip_bad, opening, split and isolated == other]
    return {
        "first": STEPS[flags.index(False)] if False in flags else "preserved",
        "flip_bad": flip_bad,
        "seams": len(links),
        "isolated": len(isolated),
    }


def ring(p):
    for panel in p.panels.values():
        edges = panel.endpoints
        if any(a[1] != b[0] for a, b in zip(edges, edges[1:] + edges[:1], strict=True)):
            raise ValueError("Expected cyclic indices")
    return {k: len(v.endpoints) for k, v in p.panels.items()}


def assess(data, sig, ref):
    m, r, g, c, w = data
    if any(m["input"][k] != v for k, v in sig.items() if k != "contour_menu"):
        raise ValueError("Unlinked rows")
    gt = reference(ref)[0]
    gs = ring(gt)
    targets = {tuple(sorted((tuple(s.a), tuple(s.b)))): s.flip for s in gt.stitches}
    geo = c["drawings"]["no_ease"]["geometry"]
    p = parse_output(compact(geo), "geometry")[0]
    sizes = ring(p)
    stitches = [(s.a, s.b, s.flip) for s in p.stitches]
    arm = "no_ease" if w["margins"]["both"] > 0 else "strong"
    scores = {}
    for k, t in {**g["traces"], "strong": r["trace"]}.items():
        z = m["choices"][k]
        if not z["complete"]:
            continue
        a = check(sizes, gs, stitches, targets, t["correspondence"])
        if a["first"] == "preserved" and not m["funnel"]["exact"]:
            raise ValueError("Map contradicts exact topology")
        scores[k] = {
            **a,
            **{s: z[s] for s in ("complete", "clean", "together", "exact_together")},
        }
    return {"tags": m["tags"], "scores": scores, "vote": arm}


def tables(rows):
    summary = []
    for tag in ("all", "unseen", "novel"):
        group = [r for r in rows if tag in r["tags"]]
        for k in ("no_ease", "strong", "vote", "seven"):
            for measure in ("complete", "clean", "together", "exact_together"):
                z = []
                for r in group:
                    keys = ALL if k == "seven" else [r["vote"] if k == "vote" else k]
                    options = [
                        r["scores"][v]
                        for v in keys
                        if v in r["scores"] and r["scores"][v][measure]
                    ]
                    if options:
                        z.append(max(options, key=lambda t: STEPS.index(t["first"])))
                summary.append(
                    {
                        "support": tag,
                        "menu": k,
                        "metric": measure,
                        "n": len(group),
                        "eligible": len(z),
                        **{
                            stage: sum(a["first"] == stage for a in z)
                            for stage in STEPS
                        },
                        "any_flip": sum(bool(a["flip_bad"]) for a in z),
                        **{
                            field: sum(a[field] for a in z)
                            for field in ("seams", "flip_bad", "isolated")
                        },
                    }
                )
    return {"sewn_map_audit.csv": summary}


def run(root, paired, refs, first, published):
    private(root)
    sources = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    h = {k: digest(root / k / "all/done.json") for k in SOURCES}
    m = sources["contour_menu"][0]
    if not (
        h["contour_menu"] == MENU
        and all(
            h[k] == HASHES[k] == m["sources"][k] for k in SOURCES if k != "contour_menu"
        )
        and digest(paired / "paired.json") == sources["contour_covariance"][0]["paired"]
    ):
        raise ValueError("Changed archives")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "helpers": {**m["helpers"], **signature(SOURCES.values())},
    }
    out = root / "sewn_map_audit"
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        data = tables([checked(out, f, i) for i in range(1, 501)])
        if old != meta or any(
            render(v) != p.read_bytes()
            for k, v in data.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed checks")
        print("Verified sewn boundary map")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in sources.items()}
        items = [checked(root / k, f, i) for k, (_, f) in sources.items()]
        rows.append({"rank": i, "input": sig, **assess(items, sig, truth[i - 1])})
    seal(out, meta, rows, first, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
