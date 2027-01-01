"""Check inferred mirror relations and unchanged seam programs on autonomous drawings."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read
from score_stitch_program import parse_output

from experiments.structure import reflected_vertices as draw
from experiments.structure import screen_panel_swap as base
from sewable.eval.metrics import match_panels
from sewable.gen.stitch_program import compact

STUDY = "reflected_screen"
MODES = ("coupled", *draw.MODES)
PAIRS = (("learned", "coupled"), ("near", "coupled"), ("learned", "near"))
DRAW = "0d2f4711753124bccb370b987de1246f4a809525882f778bc9712f4787960ab3"
store = base.store


def identify(links, lookup, truth):
    called = set()
    unmapped = 0
    for a, b in links:
        if a not in lookup or b not in lookup:
            unmapped += 1
        else:
            called.add(tuple(sorted((lookup[a], lookup[b]))))
    correct = len(called & truth)
    return {
        "called": len(links),
        "targets": len(truth),
        "unmapped": unmapped,
        "hit": correct,
        "extra": len(links) - correct,
        "miss": len(truth) - correct,
        "any_hit": int(correct > 0),
        "any_extra": int(len(links) > correct),
    }


def evaluate(i, items, sig, ref):
    row, hist, corner = items
    if (
        not hist["input"]["corner_draw"]
        == row["input"]["corner_draw"]
        == sig["corner_draw"]
    ):
        raise ValueError("Changed base drawing")
    orig = draw.source.entry(corner, "coupled_image")
    d = orig["drawing"]
    ops = orig["rules"]["image"]
    z = hist["scores"]["coupled_image"]["raw"]
    scores = {"coupled": {k: z[k] for k in base.FIELDS}}
    gt = base.audit.reference(ref)
    if i <= 8 and base.single(d, ops, gt)[0] != scores["coupled"]:
        raise ValueError("Different baseline")
    mapping = {}
    info = {}
    if row["drawings"]["learned"]["links"]:
        pred = parse_output(compact(d["geometry"]), "geometry")[0]
        mapping = {x: y for x, y, _ in match_panels(pred, gt[0])["pairs"]}
    named = {k: t for k, t in row["slots"].items() if t in gt[0].panels}
    truth = draw.fit.pairs(ref)
    cache = {compact(d): scores["coupled"]}
    for k in draw.MODES:
        v = row["drawings"][k]
        links = v["links"]
        j = compact(v["drawing"])
        if j not in cache:
            cache[j] = base.single(v["drawing"], ops, gt)[0]
        scores[k] = cache[j]
        differs = int(
            any(mapping.get(x) != named.get(x) for pair in links for x in pair)
        )
        info[k] = {
            "changed": int(j != compact(d)),
            "disagree": differs,
            "capped": v["capped"],
            "peak_um": v["peak_um"],
            "skipped": row["skipped"],
            "geometry": identify(links, mapping, truth),
            "named": identify(links, named, truth),
        }
    return {
        **{k: hist[k] for k in ("group", "unseen", "novel", "exact")},
        "scores": scores,
        "info": info,
    }


def tables(rows):
    totals = {}
    pairs = []
    links = []
    splits = []
    for g, n in base.SUPPORT.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Changed cohort")
        for m in MODES:
            z = {k: sum(r["scores"][m][k] for r in seq) for k in base.FIELDS}
            for k in ("iou_ppm", "f1_ppm"):
                z[k + "_sum"] = z[k]
                z[k] = round(z[k] / n)
            totals[g, m] = {"group": g, "arm": m, "n": n, **z}
        for a, b in PAIRS:
            diff = [
                [r["scores"][a][k] - r["scores"][b][k] for k in base.FIELDS]
                for r in seq
            ]
            pairs.extend(
                {"group": g, "arm": a, "control": b, **p}
                for p in base.intervals(seq, base.FIELDS, diff)
            )
        for m in draw.MODES:
            zz = [r["info"][m] for r in seq]
            for mode in ("geometry", "named"):
                data = [r[mode] for r in zz]
                links.append(
                    {
                        "group": g,
                        "arm": m,
                        "map": mode,
                        "n": n,
                        **{f: sum(v[f] for v in data) for f in data[0]},
                        **{
                            f: sum(v[f] for v in zz)
                            for f in ("changed", "capped", "skipped")
                        },
                        "peak_um": max(r["peak_um"] for r in zz),
                    }
                )
            for differ in (0, 1):
                pop = [r for r in seq if r["info"][m]["disagree"] == differ]
                a = {"group": g, "arm": m, "disagree": differ, "n": len(pop)}
                for key in ("complete", "full_rule", "t1_fail"):
                    delta = [
                        r["scores"][m][key] - r["scores"]["coupled"][key] for r in pop
                    ]
                    a[key + "_up"] = delta.count(1)
                    a[key + "_down"] = delta.count(-1)
                splits.append(a)
    flags = []
    for m in draw.MODES:
        z = base.gate(totals["all", m], totals["all", "coupled"])
        novel = int(
            totals["novel", m]["complete"] >= totals["novel", "coupled"]["complete"] + 2
        )
        flags.append(
            {
                "arm": m,
                **z,
                "novel_gain": novel,
                "project": int((z["gain"] or novel) and z["cuts"] and z["fidelity"]),
            }
        )
    return {
        f"reflected_{k}.csv": v
        for k, v in (
            ("scores", list(totals.values())),
            ("pairs", pairs),
            ("links", links),
            ("changes", splits),
            ("gate", flags),
        )
    }


def run(root, paired, refs, full, published):
    cfg = read(root / draw.STUDY / "protocol.json")
    hist = read(root / "corner_grade" / "protocol.json")
    if (
        cfg["code"] != digest(Path(draw.__file__))
        or cfg["spec"] != digest(draw.fit.SPEC)
        or hist["paired"] != digest(paired / "paired.json")
        or hist["refs"] != digest(refs)
        or cfg["fit"] != draw.FIT
    ):
        raise ValueError("Inconsistent archive")
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "paired": hist["paired"],
        "refs": hist["refs"],
        "archives": {
            draw.STUDY: DRAW,
            "corner_grade": base.BASE,
            "corner_draw": draw.source.ARCHIVES["corner_draw"],
        },
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    cohort = store.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(i, items, sig, cohort[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
