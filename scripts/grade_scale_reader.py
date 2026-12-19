"""Grade fixed-role scale decisions after sealing all 500 image predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_interval_neighbors import TYPED, grade
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_scale_reader import ARMS, PARENT, PLAN
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval

SEALED = "4a2f4e35259775f5634940a9fa153c4c94f3577f2efc6e29bfc338a9a19a33c0"
PREVIOUS = "7d4a4586499b714bbd44a48255a877076a1b5bde4f978a2f0353ec409e2d8c94"


def evaluate(ref, a, b, pred, old):
    truth = expected(*reference(ref))
    target = rings(
        annotated(structure(json.loads(ref["geometry_text"])), truth=truth), True
    )
    out = {}
    for key in TYPED:
        seed = key.split("_")[1]
        draw = (a["plans"] if key == TYPED[0] else b["plans"][seed])["typed"]
        data = named(draw)
        memo = {}
        row = {}

        def roles(ops):
            return [op[:2] if op else 0 for op in ops]

        for arm in ARMS:
            ops = pred["runs"][key][arm]
            if roles(ops) != roles(draw["operations"]):
                raise ValueError("Changed role")
            token = json.dumps(ops)
            if token not in memo:
                memo[token] = grade(
                    data,
                    ops,
                    truth,
                    target,
                    old["results"][key]["original"]["level"] > 0,
                )
            row[arm] = memo[token]
        if any(row[k] != old["results"][key][k] for k in ("original", "fixed")):
            raise ValueError("Grade drift")
        out[key] = row
    return out


def tables(rows, first):
    counts = []
    deltas = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Wrong subset")
        if not g:
            continue
        for k in TYPED:
            for p in ARMS:
                z = [r["results"][k][p] for r in g]
                hits = sum(v["level"] == 4 for v in z)
                counts.append(
                    dict(
                        support=tag,
                        plan=k,
                        reader=p,
                        n=len(z),
                        full=hits,
                        fail=len(z) - hits,
                        **{
                            f: sum(v[f] for v in z)
                            for f in ("full_rule", "three", "target", "side")
                        },
                    )
                )
        if first:
            continue
        result = {
            p: np.array(
                [[int(r["results"][k][p]["level"] == 4) for k in TYPED] for r in g]
            )
            for p in ARMS
        }
        keys = [p for p in ARMS if p != "bits5"]
        change = np.stack([result["bits5"] - result[p] for p in keys], axis=-1)
        delta = change.mean(1)
        for p, ci, z, d in zip(
            keys,
            interval(delta),
            cluster([r["group"] for r in g], delta),
            np.moveaxis(change, -1, 0),
            strict=True,
        ):
            deltas.append(
                {
                    "support": tag,
                    "control": p,
                    "images": len(g),
                    "plans": d.size,
                    "bits5": int(result["bits5"].sum()),
                    "other": int(result[p].sum()),
                    "gain": int((d > 0).sum()),
                    "loss": int((d < 0).sum()),
                    "delta_ppm": int(ci[0]),
                    "lo_ppm": int(ci[1]),
                    "hi_ppm": int(ci[2]),
                    "groups": z["groups"],
                    "cluster_lo": z["lo_ppm"],
                    "cluster_hi": z["hi_ppm"],
                }
            )
    out = {"scale_reader.csv": counts}
    if not first:
        out["scale_effects.csv"] = deltas
    return out


def run(root, paired, refs, first, published):
    private(root)
    sources = {
        "typed_draw": "plan_typed_links",
        "typed_repeat_draw": "repeat_typed_draw",
        "interval_grade": "grade_interval_neighbors",
        "scale_prediction": "predict_scale_reader",
    }
    src = {k: inputs(root / k, "all", v) for k, v in sources.items()}
    seals = {k: digest(root / k / "all/done.json") for k in src}
    saved = src["interval_grade"][0]
    current = src["scale_prediction"][0]
    if (
        seals["scale_prediction"] != SEALED
        or seals["interval_grade"] != PREVIOUS
        or current["plan"] != digest(PLAN)
        or not saved["paired"] == current["paired"] == digest(paired / "paired.json")
        or saved["refs"] != digest(refs)
        or not current["inputs"]["interval_predictions"]
        == saved["inputs"]["interval_predictions"]
        == PARENT
        or any(
            saved["inputs"][k] != seals[k] for k in ("typed_draw", "typed_repeat_draw")
        )
    ):
        raise ValueError("Wrong study")
    record = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                *sources.values(),
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "score_coupled_images",
                "score_rule_recovery",
                "score_stitch_program",
                "cluster_plan_rules",
                "summarize_visual_mates",
                "marginal_draw",
            )
        ),
        "inputs": seals,
        "paired": saved["paired"],
        "refs": saved["refs"],
    }
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        ids = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        a, b, old, pred = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if any(old["input"][k] != d for k, d in pred["input"].items()) or any(
            old["input"][k] != ids[k] for k in ("typed_draw", "typed_repeat_draw")
        ):
            raise ValueError("Wrong case")
        rows.append(
            {
                "rank": i,
                "input": ids,
                "group": old["group"],
                "novel": old["novel"],
                "unseen": old["unseen"],
                "results": evaluate(truth[i - 1], a, b, pred, old),
            }
        )
    out = root / "scale_grade"
    data = tables(rows, first)
    if not published:
        seal(out, record, rows, first, data)
    part = "first" if first else "all"
    check, saved = inputs(out, part, Path(__file__).stem)
    if check != record or any(
        checked(out, saved, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Different case")
    for k, table in data.items():
        path = out / part / k
        if (
            render(table) != path.read_bytes()
            or published
            and render(table) != Path("reports", k).read_bytes()
        ):
            raise ValueError("Different summary")
        print(k, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
