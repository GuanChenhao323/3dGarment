"""Freeze all image-only closure variants before measuring reference-family effects."""

import argparse
import json
from pathlib import Path

import torch
from compare_visible_repairs import pair
from guard_cut_geometry import failures
from minimum_seam_radius import individual
from ordered_maps import alternatives
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from seam_reach import floor_error
from witness_obstructions import minimum_counts

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_novel_counts as model
from experiments.structure import novel_closure as src
from sewable.check.seamline import seam_line_residual
from sewable.gen.stitch_program import compact

SPEC = Path("docs/image-closure.md")
STUDY = "image_closure"
ARCHIVES = {k: model.ARCHIVES[k] for k in ("plans", "draw")}
MASK = "audit_vector_correspondence"
FAMILIES = ("seam_equal", "ease", "gather")
GROUPS = ("all", "unseen", "novel", "exact", "other")


def family_effects(blocks, n, local):
    def cost(m):
        vals = local(m)
        size = len(m) // 2
        return [
            size + sign * (vals[2][k][j] - vals[0][k][j])
            for k in FAMILIES
            for j in (0, 1)
            for sign in (1, -1)
        ]

    if src.ARMS[:3] != ("predicted", "free", "equal"):
        raise ValueError("Changed order")
    vec = iter(minimum_counts(blocks, cost))
    return {
        k: {m: {"low": next(vec) - n, "high": n - next(vec)} for m in src.METRICS}
        for k in FAMILIES
    }


def measure(drawings, target, truth):
    graph = old.structure(drawings["predicted"]["geometry"])
    blocks = alternatives(graph, target)
    addr = {u for a, b, _ in graph[1] for u in (a, b)}
    cache = {}
    extra = {}
    for arm in src.ARMS:
        d = drawings[arm]
        if d["status"] != "ok":
            extra[arm] = {"rejected": 1, "cut": 0}
            continue
        if old.structure(d["geometry"]) != graph:
            raise ValueError("Changed topology")
        p = parse_output(compact(d["geometry"]), "geometry")[0]
        extra[arm] = {"rejected": 0, "cut": int(bool(failures(p)))}
        cache[arm] = {
            a: (individual(p.edge(a), 10.0)[0], p.edge(a).length()) for a in addr
        }
    known = {}

    def local(m):
        if id(m) in known:
            return known[id(m)]
        values = [{k: [0, 0] for k in FAMILIES} for arm in src.ARMS]
        for a, b, _ in graph[1]:
            if a not in m:
                continue
            kind, donor, value, _ = truth[pair(m[a], m[b])]
            if m[b] == donor:
                a, b = b, a
            if m[a] != donor:
                raise ValueError("Bad endpoint")
            for j, arm in enumerate(src.ARMS):
                x = values[j][kind]
                if arm not in cache:
                    x[0] += 1
                    x[1] += 1
                    continue
                (ra, la), (rb, lb) = cache[arm][a], cache[arm][b]
                x[0] += int(floor_error([kind, a, b, value], ra, rb) > 3.000001)
                x[1] += int(seam_line_residual(kind, la, lb, value) > 3)
        known[id(m)] = values
        return values

    def totals(m):
        return [[sum(t[j] for t in v.values()) for j in (0, 1)] for v in local(m)]

    best, pairs = src.contrast(blocks, len(truth), totals)
    families = family_effects(blocks, len(truth), local)
    for metric in src.METRICS:
        if (
            not sum(v[metric]["low"] for v in families.values())
            <= pairs["equal"][metric]["low"]
            <= pairs["equal"][metric]["high"]
            <= sum(v[metric]["high"] for v in families.values())
        ):
            raise ValueError("Invalid family envelope")
    return {
        "n": len(truth),
        "scores": {k: {**best[k], **extra[k]} for k in src.ARMS},
        "pairs": pairs,
        "family": families,
        "sizes": {k: sum(v[0] == k for v in truth.values()) for k in FAMILIES},
    }


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Wrong ranks")
    scores = []
    pairs = []
    families = []
    for group in GROUPS:
        full = [r for r in rows if group == "all" or r[group]]
        sub = [r for r in full if r["eligible"]]
        for arm in src.ARMS:
            xs = [x["scores"][arm] for x in sub]
            scores.append(
                {
                    "group": group,
                    "arm": arm,
                    "n": len(full),
                    "eligible": len(xs),
                    "seams": sum(x["n"] for x in sub),
                    **{
                        f: sum(z[f] for z in xs)
                        for f in ("excluded", "over", "cut", "rejected")
                    },
                    "no_exclusions": sum(z["excluded"] == 0 for z in xs),
                }
            )
        for metric in src.METRICS:
            for arm in src.ARMS[1:]:
                xs = [x["pairs"][arm][metric] for x in sub]
                w = sum(z["low"] > 0 for z in xs)
                l = sum(z["high"] < 0 for z in xs)
                tie = sum(z["low"] == z["high"] == 0 for z in xs)
                pairs.append(
                    {
                        "group": group,
                        "control": arm,
                        "metric": metric,
                        "low": sum(z["low"] for z in xs),
                        "high": sum(z["high"] for z in xs),
                        "win": w,
                        "loss": l,
                        "tie": tie,
                        "sensitive": len(xs) - w - l - tie,
                    }
                )
            for k in FAMILIES:
                vals = [x["family"][k][metric] for x in sub]
                families.append(
                    {
                        "group": group,
                        "family": k,
                        "metric": metric,
                        "seams": sum(x["sizes"][k] for x in sub),
                        "low": sum(z["low"] for z in vals),
                        "high": sum(z["high"] for z in vals),
                    }
                )
    return {
        "image_closure.csv": scores,
        "image_closure_pairs.csv": pairs,
        "image_closure_families.csv": families,
    }


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    prior,
    trained,
    root,
    paired,
    refs,
    published,
):
    old.private(root)
    archives = {d: (root / d, old.bind(root / d, h)) for d, h in ARCHIVES.items()}
    weights = [
        old.digest(p / "done.json") for p in (plain, relations, fit, prior, trained)
    ]
    if weights != old.read(root / "draw/protocol.json")["weights"]:
        raise ValueError("Changed weights")
    out = root / STUDY
    pred = out / "drawings"
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "weights": weights,
        "paired": old.digest(paired / "paired.json"),
        "helper": old.digest(Path(src.__file__)),
        "model": old.digest(Path(model.__file__)),
    }
    for path in (out, pred):
        meta = (
            stamp
            if path == pred
            else {**stamp, "mask": old.ARCHIVES[MASK], "refs": old.digest(refs)}
        )
        if not published:
            path.mkdir(exist_ok=True)
            old.record_json(path / "protocol.json", meta)
        if old.read(path / "protocol.json") != meta:
            raise ValueError("Changed sources")
    ctx = (
        None
        if published
        else model.context(
            features, data, serial, plain, relations, fit, prior, trained, paired
        )
    )
    for part, n in (("first", 8), ("all", 500)):
        results = []
        if not published:
            for i in range(1, n + 1):
                raw = old.checked(*archives["draw"], i)
                t = old.checked(*archives["plans"], i)["plans"]["joint"]["actions"]
                item = raw["drawings"][raw["owners"]["joint"]]["entries"]["separate"]
                results.append(
                    {"rank": i, "drawings": src.intervention(ctx, i, t, item)}
                )
                if i % 100 == 0:
                    print("draw", i, flush=True)
            model.save(pred, part, results, False)
        old.base.check(pred, part)
        files = old.read(pred / part / "done.json")["files"]
        truth = old.cohort(paired, refs)
        idx = old.bind(root / MASK, old.ARCHIVES[MASK])
        rows = []
        for i in range(1, n + 1):
            r = old.checked(pred, files, i)
            v = old.checked(root / MASK, idx, i)
            drawings = r["drawings"]
            ref = truth[i - 1]
            target = old.structure(json.loads(ref["geometry_text"]))
            z = old.compare(old.structure(drawings["predicted"]["geometry"]), target)
            if z != v["levels"]:
                raise ValueError("Different eligibility")
            row = {
                "rank": i,
                "input": files[f"case_{i:03d}.json"],
                "eligible": z["oriented"],
                "unseen": v["unseen"],
                "novel": v["novel"],
                "exact": z["exact"],
                "other": z["oriented"] - z["exact"],
            }
            if row["eligible"]:
                row.update(measure(drawings, target, expected(*reference(ref))))
            rows.append(row)
            if i % 100 == 0:
                print("grade", i, flush=True)
        model.save(out, part, rows, published, tables(rows) if part == "all" else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior",
        "trained",
        "root",
        "paired",
        "refs",
    ):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
