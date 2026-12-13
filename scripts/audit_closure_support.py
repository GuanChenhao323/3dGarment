"""Cross target novelty with actual generated support, preserving rejected outputs."""

import argparse
import json
from pathlib import Path

from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_structural_closure import ARMS
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import contour_key, structure

from sewable.gen.train import target_of

KINDS = ("exact", "runs")


def codes(obj):
    graph = structure(obj)
    return {k: contour_key(*graph, collapse=k == "runs") for k in KINDS}


def bucket(ref, generated, inventory):
    x = "new" if ref not in inventory else "seen"
    y = (
        "reject"
        if generated is None
        else ("new" if generated not in inventory else "seen")
    )
    return x + "_" + y


def report(rows):
    table = []
    for k in KINDS:
        for group in sorted({x[k]["group"] for x in rows}):
            cohort_ = [x for x in rows if x[k]["group"] == group]
            for m in ARMS:
                seq = [x["scores"][m] for x in cohort_]
                table.append(
                    {
                        "support": "total",
                        "scope": k,
                        "subset": group,
                        "method": m,
                        "n": len(rows),
                        "designs": len(seq),
                        "recovered": sum(x[k]["same"] for x in cohort_),
                        "recovered_verified": sum(
                            x[k]["same"] * x["scores"][m]["verified"] for x in cohort_
                        ),
                        "recovered_structures": len(
                            {x[k]["target"] for x in cohort_ if x[k]["same"]}
                        ),
                        "target_structures": len({x[k]["target"] for x in cohort_}),
                        "output_structures": len(
                            {
                                x[k]["output"]
                                for x in cohort_
                                if x[k]["output"] is not None
                            }
                        ),
                        **{
                            f: sum(z[f] for z in seq)
                            for f in (
                                "verified",
                                "complete",
                                "t2",
                                "pinned",
                                "pinned_over",
                                "nonmodal",
                                "nonmodal_hit",
                                "iou_ppm",
                                "f1_ppm",
                            )
                        },
                        "fewer": sum(
                            z["pinned_over"] < x["scores"]["backoff"]["pinned_over"]
                            for x, z in zip(cohort_, seq, strict=True)
                        ),
                        "more": sum(
                            z["pinned_over"] > x["scores"]["backoff"]["pinned_over"]
                            for x, z in zip(cohort_, seq, strict=True)
                        ),
                    }
                )
    return {"support.csv": table}


def run(paired, refs, vec, draw, grade, out, first):
    roots = (vec, draw, grade)
    names = (
        "draw_panel_vectors",
        "draw_structural_closure",
        "grade_structural_closure",
    )
    meta, locks = zip(
        *(inputs(p, "all", n) for p, n in zip(roots, names, strict=True)), strict=True
    )
    hashes = [digest(p / "all/done.json") for p in roots]
    train = paired / "geometry.train.jsonl"
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[1]["inputs"][1] != hashes[0]
        or meta[1]["paired"] != digest(paired / "paired.json")
        or meta[2]["inputs"][-1] != digest(draw / "protocol.json")
        or meta[2]["refs"] != digest(refs)
        or digest(train) != read(paired / "paired.json")["train"]["geometry"]["sha256"]
    ):
        raise ValueError("Wrong archives")
    inventory = {k: set() for k in KINDS}
    ids = set()
    for x in records(train):
        if x["split"] != "train" or x["design_id"] in ids:
            raise ValueError("Bad training set")
        ids.add(x["design_id"])
        for k, code in codes(json.loads(target_of(x))).items():
            inventory[k].add(code)
    if len(ids) != 10000:
        raise ValueError("Truncated inventory")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[2]["helpers"],
                **signature((*names, "audit_stitch_novelty", "stitch_topology")),
            },
            "inputs": hashes,
            "sizes": {k: len(x) for k, x in inventory.items()},
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        b, d, g = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        hh = [h[f] for h in locks]
        if d["input"][1] != hh[0] or g["input"][-1] != hh[1] or ref["design_id"] in ids:
            raise ValueError("Unpaired input")
        target = codes(json.loads(ref["geometry_text"]))
        orig = b["drafts"]["free"]["drawing"]
        output = (
            codes(orig["geometry"]) if orig["status"] == "ok" else dict.fromkeys(KINDS)
        )
        if any(
            codes(z["drawing"]["geometry"]) != output for z in d["entries"].values()
        ):
            raise ValueError("Changed graph")
        if (target["exact"] not in inventory["exact"]) != bool(g["unseen"]):
            raise ValueError("Unseen flag changed")
        row = {
            k: {
                "target": target[k],
                "output": output[k],
                "same": int(target[k] == output[k]),
                "group": bucket(target[k], output[k], inventory[k]),
            }
            for k in KINDS
        }
        for v in g["scores"].values():
            if v["exact_verified"] != row["exact"]["same"] * v["verified"]:
                raise ValueError("Different exact score")
        record_json(
            out / f,
            {"rank": i, "source": stamp, "input": hh, **json.loads(json.dumps(row))},
        )
        files[f] = digest(out / f)
        rows.append({**row, "scores": g["scores"]})
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("paired", "refs", "vec", "draw", "grade", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
