"""Classify fixed-map residual changes by assigned role and structural agreement."""

import argparse
from pathlib import Path

from add_ease_instructions import entries
from audit_closure_anchors import subset
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from seam_fragments import signature

NAMES = (
    "audit_closure_anchors",
    "grade_panel_vectors",
    "draw_signed_feed",
    "draw_geometry_controls",
    "draw_structural_closure",
)


def assigned(side, c):
    if not c:
        return None
    if c[0] != "gather":
        raise ValueError("Wrong role")
    return tuple(side[c[1]])


def case(a, b, s, z, d):
    if not a["kinds"]:
        return []
    x = entries(s, z, d)
    ops = b["proof"]["late"]["initial"]["ops"]
    if [subset(t) for t in ops] != a["kinds"]:
        raise ValueError("Different reference")
    sts = x["separate"]["drawing"]["geometry"]["stitches"]
    ids = {pair(*st[:2]): i for i, st in enumerate(sts)}
    methods = ("separate", "local", "backoff")
    if any(
        x[k]["drawing"]["geometry"]["stitches"] != sts or len(x[k]["rules"]) != len(sts)
        for k in methods
    ):
        raise ValueError("Changed addresses")
    result = []
    for i, t in enumerate(ops):
        j = ids[pair(*t[1:3])]
        pred, local, backoff = [assigned(sts[j], x[k]["rules"][j]) for k in methods]
        votes = int(pred == local) + int(pred == backoff)
        label = (
            "plain"
            if pred is None
            else ("agreed" if votes == 2 else "one" if votes else "alone")
        )
        direction = int(t[0] == "gather" and pred == tuple(t[1]))
        result.append(
            {
                "kind": a["kinds"][i],
                "role": label,
                "donor": direction,
                **{m: int(i in a["errors"][m]) for m in ("ee", "ss", "s", "es", "se")},
            }
        )
    return result


def report(seq):
    table = []
    for support, part in (("all", seq), ("unseen", [r for r in seq if r["unseen"]])):
        group = [item for r in part for item in r["seams"]]
        for kind in ("seam_equal", "ease", "modal", "nonmodal"):
            for role in ("plain", "agreed", "one", "alone"):
                values = [r for r in group if r["kind"] == kind and r["role"] == role]
                fixed = [v for v in values if v["ee"] and not v["ss"]]
                harmed = [v for v in values if v["ss"] and not v["ee"]]
                table.append(
                    {
                        "support": support,
                        "kind": kind,
                        "role": role,
                        "matched": len(values),
                        "donor": sum(v["donor"] for v in values),
                        "fixed": len(fixed),
                        "harmed": len(harmed),
                        "fixed_donor": sum(v["donor"] for v in fixed),
                        "harm_at_closure": sum(v["s"] for v in harmed),
                        "harm_with_es": sum(v["es"] for v in harmed),
                        "harm_with_se": sum(v["se"] for v in harmed),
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
        or [meta[0]["inputs"][j] for j in (3, 1, 0)] != hashes[1:4]
        or meta[4]["inputs"][2:4] != hashes[2:4]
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
                    (*NAMES, "add_ease_instructions", "compare_visible_repairs")
                ),
            },
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "attribute_closure_errors")[1]
    seq = []
    files = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        hh = [v[f] for v in h]
        a, b, s, z, d = [checked(p, v, i) for p, v in zip(roots, h, strict=True)]
        if [a["input"][j] for j in (3, 1, 0)] != hh[1:4] or d["input"][2:4] != hh[2:4]:
            raise ValueError("Unpaired input")
        row = {
            "rank": i,
            "source": stamp,
            "input": hh,
            "unseen": a["unseen"],
            "seams": case(a, b, s, z, d),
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
