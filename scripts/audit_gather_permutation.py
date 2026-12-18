"""Compare original and name-restricted matching on fully occupied predicted contacts."""

import argparse
from pathlib import Path

from bound_gather_loss import ARMS
from bound_gather_loss import PLAN as LOSS
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from paired_controls import references
from paired_program_peers import archive
from predict_stitch_program import digest
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from select_by_draft import predictions

from sewable.eval.metrics import _geoms, _match_geoms, chamfer_2d, match_edges

SOURCE = "c420ab9898de7fc13b6bab78f7ae65d645786c27e649eadfba414cd9a06b9d7a"
PLAN = Path("docs/gather-permutation.md")


def compare(pairs, truth, mapping):
    mapped = {
        pair(mapping[a], mapping[b]): f
        for (a, b), f in pairs.items()
        if a in mapping and b in mapping
    }
    if len(mapped) > len(pairs):
        raise ValueError("Different stitch count")
    return int(mapped.keys() == truth.keys() and len(mapped) == len(pairs)), int(
        mapped == truth and len(mapped) == len(pairs)
    )


def swaps(names):
    return bool(
        any(k != v for k, v in names.items())
        and all(names.get(v) == k for k, v in names.items())
    )


def evaluate_map(p, t, old):
    a, b = _geoms(p, 2.0, "centroid"), _geoms(t, 2.0, "centroid")
    match = _match_geoms(a, b, None)["pairs"]
    opt = {i: j for i, j, _ in match}
    same = {i: i for i in p.panels.keys() & t.panels.keys()}
    all_names = p.panels.keys() == t.panels.keys()
    gap = None
    if all_names:
        targets = {v.name: v.samples for v in b}
        gap = sum(chamfer_2d(v.samples, targets[v.name]) for v in a) - sum(
            v for _, _, v in match
        )
        if gap < -1e-6:
            raise ValueError("Shape assignment was not minimal")
    pairs = {pair(s.a, s.b): s.flip for s in p.stitches}
    truth = {pair(s.a, s.b): s.flip for s in t.stitches}
    sewn = all(k[0] in same for v in (pairs, truth) for edge in v for k in edge)
    out = {
        "sewn": int(sewn),
        "bijective": int(all_names),
        "permuted": int(all_names and opt != same),
        "swaps": int(all_names and swaps(opt)),
        "gap": gap,
    }
    for k, m in (("original", opt), ("named", same), ("index", same)):
        edges = {}
        for x, y in m.items():
            pp, gt = p.panels[x], t.panels[y]
            link = (
                {j: j for j in range(min(len(pp.edges), len(gt.edges)))}
                if k == "index"
                else match_edges(pp, gt)
            )
            edges.update({(x, j): (y, l) for j, l in link.items()})
        out[k], out[k + "_flip"] = compare(pairs, truth, edges)
    if out["original"] != old["complete"] or not old["partners"]:
        raise ValueError("Changed independent match")
    out["rescued"] = int(not out["original"] and out["named"])
    out["rescued_flip"] = out["rescued"] * out["named_flip"]
    out["rescued_swaps"] = out["rescued"] * out["swaps"]
    out["rescued_tie"] = int(out["rescued"] and gap is not None and gap <= 1e-6)
    out["rescued_small"] = int(out["rescued"] and gap is not None and 1e-6 < gap <= 1.0)
    out["rescued_large"] = int(out["rescued"] and gap is not None and gap > 1.0)
    return out


def tables(rows):
    result = []
    for name, size in (("original", 52), ("margin", 15)):
        subset = [r for r in rows if r["subset"] == name]
        if len(subset) != size:
            raise ValueError("Selection drift")
        keys = [k for k in next(iter(subset[0]["eligible"].values())) if k != "gap"]
        for arm in (*ARMS, "either"):
            items = [
                [v for k, v in r["eligible"].items() if arm in (k, "either")]
                for r in subset
            ]
            vals = {
                k: sum(max((v[k] for v in vs), default=0) for vs in items) for k in keys
            }
            gaps = [v["gap"] for vs in items for v in vs if v["gap"] is not None]
            result.append(
                {
                    "subset": name,
                    "arm": arm,
                    "n": size,
                    "eligible": sum(bool(vs) for vs in items),
                    **vals,
                    "maps": len(gaps),
                    "gap_sum_um": round(1000 * sum(gaps)),
                    "gap_max_um": round(1000 * max(gaps, default=0)),
                }
            )
    return {"gather_loss_permutation.csv": result}


def run(val, refs, root, first, published):
    source = root / "gather_loss_grade"
    meta, f = inputs(source, "all", "bound_gather_loss")
    if (
        digest(source / "all/done.json") != SOURCE
        or meta["plan"] != digest(LOSS)
        or meta["metrics"] != digest(Path("sewable/eval/metrics.py"))
    ):
        raise ValueError("Stale binding")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "source": SOURCE,
        "refs": digest(refs),
        "helpers": {
            **meta["helpers"],
            **signature(("bound_gather_loss", "paired_controls", "select_by_draft")),
        },
    }
    out = root / "gather_permutation"
    if published:
        prev, ff = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, ff, i) for i in range(1, 501)]
        if stamp != prev or any(
            r["input"] != f[f"case_{i:03d}.json"] for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Input drift")
        for k, v in tables(rows).items():
            if (
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Summary drift")
        print("Verified panel permutations")
        return
    info, texts = predictions(val)
    cases = info["cases"]
    truth = references(cases[:8] if first else cases, "val", refs)

    def evaluate(i, name):
        r = checked(source, f, i)
        eligible = [a for a in ARMS if r["nonmodal"] and r[a]["stages"]["partners"]]
        out = {"input": f[name], "subset": "other", "eligible": {}}
        if eligible:
            t, _ = reference(truth[cases[i - 1]["garment_id"]])
            for a in eligible:
                p = parse_output(texts[a][i - 1], a)[0]
                out["eligible"][a] = evaluate_map(p, t, r[a]["stages"])
            out["subset"] = (
                "original"
                if any(v["original"] for v in out["eligible"].values())
                else "margin"
            )
            if out["subset"] == "margin" and r["missing"]:
                raise ValueError("Unexpected group")
        return out

    rows = archive(out, stamp, first, evaluate, tables)
    if not first:
        for k in tables(rows):
            print(k, digest(out / "all" / k))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "root"):
        ap.add_argument(k, type=Path)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(ap.parse_args()))
