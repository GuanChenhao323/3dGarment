"""Reference-only ceilings on switching entire forecasts versus individual commands."""

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_ordered_instructions import annotated
from audit_ordered_instructions import quality as evaluate_quality
from free_boundary_lengths import restore
from score_stitch_program import parse_output
from screen_panel_edits import accepts

from experiments.structure import grade_role_votes as r

g = r.g
s = r.s
FULL = "b5017f00a379f95fc1268dbd9736f28fa1f8634d997b11e68cddb31dedb6472f"
SETS = {
    "program": ["program"],
    "plus": ["program", "locked"],
    "locked": ["program", *(k for k in r.METHODS if k.startswith("locked"))],
    "all": [*s.METHODS, *r.model.METHODS],
}


def bounds(masks, keys):
    values = [masks[k] for k in keys]
    result = {}
    for j, name in enumerate(("side", "rule", "joint")):
        rows = [v[j] for v in values]
        if not rows[0]:
            raise ValueError("No complete seams")
        attainable = [any(t) for t in zip(*rows, strict=True)]
        result["whole_" + name] = int(any(all(t) for t in rows))
        result["seam_" + name] = int(all(attainable))
        if j == 1:
            result["hits"] = sum(attainable)
            result["gained"] = sum(attainable) - sum(masks["program"][j])
    return result


def flags(codes, obj, links, labels, lens, verified):
    out = [[], [], []]
    for link, op, c in zip(links, r.expand(obj, codes), codes, strict=True):
        if link["source"] != "gt_match":
            raise ValueError("Unexpected unmatched stitch")
        u = tuple(link["gt"][0])
        target = labels[u][2]
        typed = (
            (c[0], c[1] == 0, c[2], None) if c else ("seam_equal", False, None, None)
        )
        quality = evaluate_quality(typed, target)
        out[0].append(quality >= 3)
        out[1].append(quality == 4)
        out[2].append(bool(verified and quality == 4 and accepts([op], lens)))
    return out


def run(features, root, paired, refs, published):
    r.private(root)
    src = s.sources(features, root, paired)
    archives = []
    for folder, h, stamp in (
        (r.STUDY, FULL, r.protocol(features, paired, refs)),
        (r.model.STUDY, r.DRAW, r.model.protocol(features, paired)),
        (g.STUDY, r.check.FULL, g.protocol(features, paired, refs)),
    ):
        v = s.verify(root / folder, h)
        if r.read(v[0] / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
        archives.append(v)
    totals = {k: Counter() for k in SETS}
    rows = []
    for i, ref in enumerate(r.cohort(paired, refs), 1):
        row, new, old = [r.checked(*a, i) for a in archives]
        rows.append(row)
        key = f"case_{i:03d}.json"
        if row["input"][:2] != [v[1][key] for v in archives[1:]]:
            raise ValueError("Unpaired results")
        z = old["scores"]["program"]
        if not z["complete"]:
            continue
        head, entry, codes, proof, _ = s.case(src, i)
        if proof[-1] != new["input"] or head != old["head"]:
            raise ValueError("Changed drawing")
        obj = entry["drawing"]["geometry"]
        p = parse_output(r.compact(obj), "geometry")[0]
        q = restore(p, **entry["solutions"]["program"]["step"])
        lens = g.previous.prior.ed.lengths(
            q, {tuple(u) for st in obj["stitches"] for u in st[:2]}
        )
        labels = annotated(
            g.old.structure(json.loads(ref["geometry_text"])),
            truth=g.old.expected(*g.old.reference(ref)),
        )[1]
        links = old["proof"]["initial"]["correspondence"]
        masks = {
            k: flags(v, obj, links, labels, lens, z["verified"])
            for k, v in {**codes, **new["codes"]}.items()
        }
        for name, a in row["scores"].items():
            side, full, joint = masks[name]
            if (all(side), sum(full), all(full), all(joint)) != (
                a["full_side"],
                a["hits"],
                a["full_rule"],
                a["on_program"],
            ):
                raise ValueError("Wrong masks")
        for k, options in SETS.items():
            totals[k].update(bounds(masks, options))
            totals[k].update(complete=1, verified=z["verified"], matched=len(links))
    for name, table in r.tables(rows).items():
        if (
            r.render(table) != Path("reports", name).read_bytes()
            or r.render(table) != (archives[0][0] / "all" / name).read_bytes()
        ):
            raise ValueError("Source table drift")
    blob = r.render([{"pool": k, "n": len(rows), **v} for k, v in totals.items()])
    if published and blob != Path("reports/role_vote_capacity.csv").read_bytes():
        raise ValueError("Aggregate drift")
    print(blob.decode("ascii"), end="")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "refs"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
