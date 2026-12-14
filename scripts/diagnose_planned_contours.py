"""Distinguish missing panel connections from errors in unsewn edge subdivision."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_planned_stitches import ARMS
from predict_stitch_program import digest, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import contour_key, structure


def measure(g, target):
    sizes = sorted(g[0].values())
    wanted = sorted(target[0].values())
    collapsed = contour_key(*g, True) == contour_key(*target, True)
    return {
        "collapsed": int(collapsed),
        "total": int(collapsed and sum(sizes) == sum(wanted)),
        "sizes": int(collapsed and sizes == wanted),
        "exact": int(contour_key(*g) == contour_key(*target)),
        "fewer": int(collapsed and sum(sizes) < sum(wanted)),
        "more": int(collapsed and sum(sizes) > sum(wanted)),
    }


def diagnose(target, d, s, old):
    selected = d["beam"][d["pick"]] if d["beam"] else None
    cache = {}
    rows = {}
    for stage, stream in [
        ("greedy", [d["greedy"]]),
        ("selected", [selected]),
        ("any", d["beam"]),
    ]:
        for a in ARMS:
            stats = []
            for cand in stream:
                if not cand:
                    continue
                actions = tuple(cand[a]["actions"])
                if actions not in cache:
                    cache[actions] = measure(shape(actions), target)
                stats.append(cache[actions])
            given = s["results"][stage][a]
            vals = {
                k: max((v[k] for v in stats), default=0)
                for k in ("collapsed", "total", "sizes", "exact")
            }
            if any(vals[k] != given[k] for k in ("collapsed", "exact")):
                raise ValueError("Mismatch in reference keys")
            prior = old["results"]["all_beams"]["beam_graph"]
            now = given["graph"]
            vals.update(
                graph=now,
                old=prior,
                overlap=now * prior,
                added=now * (1 - prior),
                lost=(1 - now) * prior,
                union=max(now, prior),
                fewer=int(
                    vals["collapsed"]
                    and all(v["fewer"] for v in stats if v["collapsed"])
                ),
                more=int(
                    vals["collapsed"]
                    and all(v["more"] for v in stats if v["collapsed"])
                ),
            )
            rows[stage + "_" + a] = vals
    return rows


def run(paired, refs, beams, decoded, struct, out, first):
    part = "first" if first else "all"
    bm, bf = inputs(beams, "all", "beam_contour_capacity")
    dm, df = inputs(decoded, "all", "decode_planned_stitches")
    sm, sf = inputs(struct, "all", "grade_planned_stitches")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and bm["sources"][1] == sm["grade"]
        and sm["draw"] == digest(decoded / "protocol.json")
        and not dm["small"]
        and dm["paired"] == digest(paired / "paired.json")
        and sm["refs"] == digest(refs)
    ):
        raise ValueError("Study mismatch")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "stitch_topology",
                    "score_anonymous_beam",
                    "grade_planned_stitches",
                    "score_coupled_images",
                )
            ),
            "sources": [digest(x / "all/done.json") for x in (beams, decoded, struct)],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "diagnose_planned_contours")[1]
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[112 : 120 if first else 500], 113):
        name = f"case_{i:03d}.json"
        if pilot and i <= 120:
            r = checked(out, pilot, i)
        else:
            b, d, s = (
                checked(x, f, i) for x, f in ((beams, bf), (decoded, df), (struct, sf))
            )
            if b["support"] != s["tags"][1] or s["input"] != df[name]:
                raise ValueError("Rank disagreement")
            target = structure(json.loads(ref["geometry_text"]))
            r = {
                "rank": i,
                "source": stamp,
                "support": b["support"],
                "results": diagnose(target, d, s, b),
            }
            record_json(out / name, r)
        rows.append(r)
        files[name] = digest(out / name)
    data = []
    for tag in ("all", "seen", "unseen"):
        g = [r["results"] for r in rows if tag in ("all", r["support"])]
        if not g:
            continue
        for name in g[0]:
            stage, a = name.split("_")
            data.append(
                dict(
                    support=tag,
                    stage=stage,
                    method=a,
                    n=len(g),
                    **{k: sum(r[name][k] for r in g) for k in g[0][name]},
                )
            )
    finish(out, part, files, {"scores.csv": data})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "beams", "decoded", "struct", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
