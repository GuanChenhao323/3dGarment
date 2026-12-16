"""Compare bounded and original curve heads at fixed images and sewing plans."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_curve_assignment import SOURCES as ORIGINAL
from grade_curve_assignment import grade
from grade_curve_assignment import tables as triple
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from seam_fragments import signature

from sewable.gen.stitch_program import compact

SOURCES = {
    **ORIGINAL,
    "bounded_draw": "draw_bounded_centers",
    "curve_grade": "grade_curve_assignment",
}
GROUPS = (
    {"graph": "bounded_graph", "shape": "graph", "free": "free"},
    {"graph": "bounded_graph", "shape": "bounded_shape", "free": "shape"},
)


def tables(rows, first):
    # Use the same 10,000 draws and intervals as the original head comparison.
    answer = {}
    seen = {}
    for group in GROUPS:
        view = [
            {
                "tags": r["tags"],
                "reason": r["reason"],
                "target": r["target"],
                **{
                    field: {k: r[field][v] for k, v in group.items()}
                    for field in ("raw", "scores")
                },
            }
            for r in rows
        ]
        for name, table in triple(view, first).items():
            for row in table:
                row["method"] = group[row["method"]]
                if "control" in row:
                    row["control"] = group[row["control"]]
                key = (
                    name,
                    *(row.get(k) for k in ("support", "method", "control", "metric")),
                )
                if key in seen:
                    if seen[key] != row:
                        raise ValueError("Conflicting totals")
                    continue
                seen[key] = row
                answer.setdefault(name, []).append(row)
    return answer


def replay(data, sig, ref):
    old = data["curve_grade"]
    new = data["bounded_draw"]
    if (
        old["input"] != {k: sig[k] for k in ORIGINAL}
        or new["original"] != sig["curve_draw"]
        or new["input"] != data["curve_draw"]["input"]
        or new["rules"] != data["curve_draw"]["rules"]
    ):
        raise ValueError("Different study rows")
    scores, raw, proof = grade({**data, "curve_draw": new}, sig, ref)
    if scores["free"] != old["scores"]["free"] or raw["free"] != old["raw"]["free"]:
        raise ValueError("Different replayed Free baseline")

    def merge(field, extra):
        return {
            **old[field],
            **{"bounded_" + k: v for k, v in extra.items() if k != "free"},
        }

    return {
        "scores": merge("scores", scores),
        "raw": merge("raw", raw),
        "proof": {"bounded_" + k: v for k, v in proof.items() if k != "free"},
        "target": old["target"],
        "tags": old["tags"],
        "reason": old["reason"],
    }


def run(paired, refs, root, first):
    private(root)
    meta, files = {}, {}
    for k, v in SOURCES.items():
        meta[k], files[k] = inputs(root / k, "all", v)
    info = meta["bounded_draw"]
    prior = meta["curve_grade"]
    if not (
        prior["paired"] == info["paired"] == digest(paired / "paired.json")
        and prior["refs"] == digest(refs)
        and info["original"] == digest(root / "curve_draw/all/done.json")
        and info["plan"] == digest(Path("docs/bounded-centers.md"))
        and info["fit"] == digest(root / "bounded_centers/full/done.json")
        and all(
            prior["sources"][k] == digest(root / k / "all/done.json") for k in ORIGINAL
        )
    ):
        raise ValueError("Stale inputs")
    out = root / "bounded_grade"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "paired": info["paired"],
            "refs": prior["refs"],
            "plan": info["plan"],
            "helpers": {
                **prior["helpers"],
                **info["helpers"],
                **signature(tuple(SOURCES.values())),
            },
            "modules": prior["modules"],
            "sources": {k: digest(root / k / "all/done.json") for k in SOURCES},
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "grade_bounded_centers")[1]
    truth = cohort(paired, refs)
    saved = {}
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        data = {k: checked(root / k, ff, i) for k, ff in files.items()}
        sig = {k: ff[name] for k, ff in files.items()}
        record = replay(data, sig, truth[i - 1])
        row = json.loads(compact(dict(source=stamp, rank=i, input=sig, **record)))
        if pilot and i in PILOT and checked(out, pilot, i) != row:
            raise ValueError("Changed bounded pilot")
        record_json(out / name, row)
        rows.append(row)
        saved[name] = digest(out / name)
        if i % 25 == 0:
            print("checked", i, flush=True)
    finish(out, "first" if first else "all", saved, tables(rows, first))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
