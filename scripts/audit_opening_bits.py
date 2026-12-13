"""Audit gather detection on fixed independent matches and count unique graphs in each beam."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_opening_bits import flags, selected
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from score_anonymous_beam import shape
from score_live_address import cohorts
from seam_fragments import signature
from stitch_topology import contour_key


def counts(stitches, ops, codes):
    lookup = {pair(*s[:2]): i for i, s in enumerate(stitches)}
    if not len(lookup) == len(codes) == len(stitches):
        raise ValueError("Bad addresses")
    tp = fp = fn = donor = 0
    matched = set()
    for op in ops:
        i = lookup[pair(*op[1:3])]
        if i in matched:
            raise ValueError("Repeated match")
        matched.add(i)
        y = codes[i]
        yes = op[0] == "gather"
        tp += int(yes and bool(y))
        fn += int(yes and not y)
        fp += int(not yes and bool(y))
        donor += int(yes and bool(y) and tuple(stitches[i][y[1]]) == tuple(op[1]))
    return {
        "stitches": len(stitches),
        "matched": len(ops),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "donor": donor,
        "predicted": sum(map(bool, codes)),
        "unmatched_called": sum(
            bool(c) for i, c in enumerate(codes) if i not in matched
        ),
    }


def audit(p, d, g, b, v):
    key = d["use"]["typed"]
    a = (
        b["drafts"]["late"]["drawing"]
        if key == "plain"
        else d["entries"][key]["drawing"]
    )
    r = b["rules"] if key == "plain" else d["entries"][key]["rules"]
    trace = (v["proof"]["late"] if key == "plain" else g["proof"][key])["initial"]
    if "swap" in d["entries"]:
        if (
            d["entries"]["swap"]["drawing"] != a
            or g["proof"]["swap"]["initial"] != trace
        ):
            raise ValueError("Changed matches")
        z = d["entries"]["swap"]["rules"]
    else:
        z = r
    if z and flags(d["paths"]["typed"], selected(p["typed"])) != list(
        map(int, map(bool, z))
    ):
        raise ValueError("Lost opener")
    result = {}
    for m, c in (("typed", r), ("swap", z)):
        if a["status"] != "ok":
            res = counts([], [], [])
        else:
            res = counts(a["geometry"]["stitches"], trace["ops"], c)
        if res["matched"] != g["scores"][m]["raw_matched"]:
            raise ValueError("Wrong reference")
        result[m] = res
    return result


def report(rows):
    table = []
    beams = []
    for tag, sub in cohorts(rows):
        for m in ("typed", "swap"):
            table.append(
                {
                    "support": tag,
                    "n": len(sub),
                    "method": m,
                    **{k: sum(r[m][k] for r in sub) for k in sub[0][m]},
                }
            )
        for m in ("plain", "canonical", "typed"):
            beams.append(
                {
                    "support": tag,
                    "n": len(sub),
                    "method": m,
                    **{
                        k: sum(r["beam"][m][k] for r in sub)
                        for k in ("paths", "unique", "duplicates")
                    },
                }
            )
    return {"summary.csv": table, "beam.csv": beams}


def run(pred, draw, grade, base, prior, out, first):
    pm, pf = inputs(pred, "all", "predict_opening_bits")
    dm, df = inputs(draw, "all", "draw_opening_bits")
    gm, gf = inputs(grade, "all", "grade_opening_bits")
    bm, bf = inputs(base, "all", "draw_panel_vectors")
    vm, vf = inputs(prior, "all", "grade_panel_vectors")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or pm["paired"] != bm["paired"]
        or dm["pred"] != digest(pred / "all/done.json")
        or dm["base"] != digest(base / "all/done.json")
        or gm["draw"] != digest(draw / "protocol.json")
        or gm["refs"] != vm["refs"]
    ):
        raise ValueError("Inputs")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **gm["helpers"],
                **signature(
                    (
                        "grade_opening_bits",
                        "score_anonymous_beam",
                        "compare_visible_repairs",
                        "stitch_topology",
                    )
                ),
            },
            "sources": [
                digest(z / "all/done.json") for z in (pred, draw, grade, base, prior)
            ],
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    n = 8 if first else 500
    cache = {}
    for i in range(1, n + 1):
        f = out / f"case_{i:03d}.json"
        p, d, g, b, v = [
            checked(z, h, i)
            for z, h in ((pred, pf), (draw, df), (grade, gf), (base, bf), (prior, vf))
        ]
        if not (
            d["input"] == pf[f.name]
            and g["input"] == df[f.name]
            and d["base"] == bf[f.name]
            and g["base"] == vf[f.name]
        ):
            raise ValueError("Pairing")
        beam = {}
        for m in ("plain", "canonical", "typed"):
            paths = p[m]["beam"]
            distinct = set()
            for path in paths:
                t = tuple(path["actions"])
                if t not in cache:
                    cache[t] = contour_key(*shape(list(t)))
                distinct.add(cache[t])
            beam[m] = {
                "paths": len(paths),
                "unique": len(distinct),
                "duplicates": int(len(distinct) < len(paths)),
            }
        row = {
            "rank": i,
            "source": stamp,
            "input": gf[f.name],
            "beam": beam,
            **{k: g[k] for k in ("population", "unseen", "novel")},
            **audit(p, d, g, b, v),
        }
        record_json(f, row)
        rows.append(row)
        files[f.name] = digest(f)
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("pred", "draw", "grade", "base", "prior", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
