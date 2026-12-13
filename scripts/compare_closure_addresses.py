"""Check initial reference address stability across the two closure starts."""

import argparse
from pathlib import Path

from audit_closure_anchors import subset
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from score_rule_recovery import SCRIPT_NAMES, materialize
from seam_fragments import signature

NAMES = ("attribute_closure_errors", *SCRIPT_NAMES)


def case(a, *records):
    if not a["seams"]:
        return []
    entries, traces = materialize(*records)
    sts = entries["prior"]["drawing"]["geometry"]["stitches"]
    ids = {pair(*s[:2]): i for i, s in enumerate(sts)}
    methods = ("equal", "separate")
    complete = all(records[5]["scores"][m]["complete"] for m in methods)
    lookup = {}
    for m in methods:
        if entries[m]["drawing"]["geometry"]["stitches"] != sts:
            raise ValueError("Stitch order changed")
        lookup[m] = {pair(*t[1:3]): t for t in traces[m]["ops"]}
    result = []
    for t, seam in zip(traces["prior"]["ops"], a["seams"], strict=True):
        key = pair(*t[1:3])
        i = ids[key]
        original = traces["prior"]["correspondence"][i]
        if (
            original["source"] != "gt_match"
            or original["stitch"] != i
            or subset(t) != seam["kind"]
        ):
            raise ValueError("Unexpected anchor")
        stable = True
        for m in methods:
            link = traces[m]["correspondence"][i]
            if link["stitch"] != i:
                raise ValueError("Changed stitch index")
            if link["source"] != "gt_match" or link["gt"] != original["gt"]:
                stable = False
            elif lookup[m].get(key) != t:
                raise ValueError("Reference instruction changed on a stable address")
        result.append({**seam, "stable": stable, "complete": complete})
    return result


def report(seq):
    table = []
    for support, part in (("all", seq), ("unseen", [r for r in seq if r["unseen"]])):
        group = [item for r in part for item in r["seams"]]
        for kind in ("seam_equal", "ease", "modal", "nonmodal"):
            for label, flags in (
                ("stable_complete", (True, True)),
                ("stable_partial", (True, False)),
                ("changed_complete", (False, True)),
                ("changed_partial", (False, False)),
            ):
                values = [
                    r
                    for r in group
                    if r["kind"] == kind and (r["stable"], r["complete"]) == flags
                ]
                fixed = [v for v in values if v["ee"] and not v["ss"]]
                harmed = [v for v in values if v["ss"] and not v["ee"]]
                table.append(
                    {
                        "support": support,
                        "kind": kind,
                        "address": label,
                        "matched": len(values),
                        "fixed": len(fixed),
                        "harmed": len(harmed),
                        "fixed_donor": sum(r["donor"] for r in fixed),
                        "harm_agreed": sum(r["role"] == "agreed" for r in harmed),
                    }
                )
    return {"composition.csv": table}


def run(roots, out, first):
    meta, h = zip(
        *(inputs(d, "all", k) for d, k in zip(roots, NAMES, strict=True)), strict=True
    )
    hashes = [digest(p / "all/done.json") for p in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or [meta[0]["inputs"][j] for j in (1, 2, 4, 3)]
        != [hashes[k] for k in (1, 2, 4, 7)]
        or meta[5]["inputs"][-1] != digest(roots[4] / "protocol.json")
    ):
        raise ValueError("Incompatible prediction sets")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "inputs": hashes,
            "helpers": {
                **meta[0]["helpers"],
                **signature(
                    (
                        *NAMES,
                        "score_rule_recovery",
                        "audit_closure_anchors",
                        "compare_visible_repairs",
                    )
                ),
            },
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "compare_closure_addresses")[1]
    seq = []
    files = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        hh = [v[f] for v in h]
        a, *records = [checked(p, v, i) for p, v in zip(roots, h, strict=True)]
        if (
            [a["input"][j] for j in (1, 2, 4, 3)] != [hh[k] for k in (1, 2, 4, 7)]
            or records[4]["input"] != [hh[k] for k in (1, 2, 3, 6, 4)]
            or records[5]["input"][0] != hh[7]
        ):
            raise ValueError("Unpaired input")
        row = {
            "rank": i,
            "source": stamp,
            "input": hh,
            "unseen": a["unseen"],
            "seams": case(a, *records),
        }
        record_json(out / f, row)
        files[f] = digest(out / f)
        if not first and i <= 8 and files[f] != pilot[f]:
            raise ValueError("Changed pilot")
        seq.append(row)
    finish(out, "first" if first else "all", files, report(seq))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("roots", type=Path, nargs=len(NAMES))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
