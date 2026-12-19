"""Grade sealed interval predictions against ordered and named development targets."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, match, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_typed_links import SUPPORT, diagnostic
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_interval_neighbors import ALL, POLICIES, SOURCES, plans
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval

SEALED = "2f823afd651fb221878e66f68291b46aec6b2878fa527d5c0725227ccd9581cb"
TYPED = ["typed_" + s for s in ALL]
FIELDS = ("target", "pred", "match", "side", "three", "full_rule")
STAGES = ("structure", "kind", "donor", "full")


def grade(data, ops, truth, target, compatible):
    seen = set()
    side = hits = 0
    for (a, b, _), op in zip(data[1], ops, strict=True):
        key = pair(a, b)
        if key in truth:
            if key in seen:
                raise ValueError("Duplicate address")
            seen.add(key)
            k, d, v, leng = truth[key]
            p = (
                ("seam_equal", a, b)
                if op == 0
                else (op[0], (a, b)[op[1]], (b, a)[op[1]], op[2])
            )
            good = agreement(k, v, leng, p, d)
            hits += good.get("three", 0)
            side += good.get("side", 0)
    full = int(bool(truth) and len(truth) == len(ops) == hits)
    level = match(rings(annotated(data, ops=ops), True), target) if compatible else 0
    return {
        "level": level,
        "full_rule": full,
        "target": len(truth),
        "pred": len(ops),
        "match": len(seen),
        "side": side,
        "three": hits,
    }


def evaluate(ref, draw, pred, old, bounds):
    truth = expected(*reference(ref))
    target = rings(
        annotated(structure(json.loads(ref["geometry_text"])), truth=truth), True
    )
    scores = {}
    for k, v in draw.items():
        check = old["results"][k]
        limit = bounds["results"][k]
        data = named(v)
        codes = pred["runs"][k]
        row = {}
        cache = {}
        for reader in POLICIES:
            ops = codes[reader]
            key = json.dumps(ops)
            if key not in cache:
                cache[key] = grade(data, ops, truth, target, check["sewn"] > 0)
            r = cache[key]
            ceiling = limit[int(reader not in ("original", "fixed", "axis"))]
            if (
                r["level"] == 4
                and ceiling < 6
                or r["level"] == 4
                and reader in ("original", "median", "mode")
                and ceiling < 7
                or min(r["level"], 3) > ceiling
            ):
                raise ValueError("Exceeded support")
            row[reader] = r
        orig = row["original"]
        base = "mode" if "marginal" in k else "operations"
        diag = diagnostic(v, truth)[base]
        if (
            codes["original"] != v[base]
            or orig["level"] != check["sewn"]
            or orig["full_rule"] != check["named"]
            or any(orig[f] != diag[f] for f in FIELDS)
        ):
            raise ValueError("Original replay drift")
        for a, b in (("joint", "median"), ("original", "fixed"), ("original", "axis")):
            if (
                min(3, row[a]["level"]) != min(3, row[b]["level"])
                or row[a]["side"] != row[b]["side"]
            ):
                raise ValueError("Changed roles")
        scores[k] = row
    return scores


def moves(x, y):
    # x and y are the control and treatment on exactly the same plans.
    return {
        name: int(np.sum((x == a) & (y == b)))
        for name, a, b in (
            ("gain_kind", 1, 4),
            ("gain_donor", 2, 4),
            ("gain_amount", 3, 4),
            ("lose_kind", 4, 1),
            ("lose_donor", 4, 2),
            ("lose_amount", 4, 3),
        )
    }


def tables(rows, first):
    out = {}
    effects = []
    changes = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Different support")
        if not g:
            continue
        keys = list(g[0]["results"])
        table = []
        for p in POLICIES:
            for k in keys + ["union"]:
                # Local sums apply to one plan only. Union maxima can come from different plans.
                cells = [
                    [r["results"][j][p] for j in (keys if k == "union" else [k])]
                    for r in g
                ]
                z = np.array([max(v["level"] for v in vs) for vs in cells])
                scores = {s: int(sum(z >= i)) for i, s in enumerate(STAGES, 1)}
                named_full = sum(max(v["full_rule"] for v in vs) for vs in cells)
                loc = {
                    f: sum(v[0][f] for v in cells) if k != "union" else ""
                    for f in FIELDS[:-1]
                }
                table.append(
                    dict(
                        plan=k,
                        reader=p,
                        n=len(g),
                        **scores,
                        fail=len(g) - scores["full"],
                        named=named_full,
                        **loc,
                    )
                )
        out["intmetric_" + tag + ".csv"] = table
        results = {
            p: np.array([[r["results"][j][p]["level"] for j in TYPED] for r in g])
            for p in POLICIES
        }
        controls = [p for p in POLICIES if p != "joint"]
        joint = results["joint"]
        delta = np.stack(
            [((joint == 4).astype(int) - (results[p] == 4)).mean(1) for p in controls],
            1,
        )
        if not first:
            ci = interval(delta)
            grouped = cluster([r["group"] for r in g], delta)
            for p, (avg, lo, hi), z in zip(controls, ci, grouped, strict=True):
                effects.append(
                    {
                        "support": tag,
                        "control": p,
                        "n": len(g),
                        "joint": int(np.sum(joint == 4)),
                        "other": int(np.sum(results[p] == 4)),
                        "delta_ppm": int(avg),
                        "lo_ppm": int(lo),
                        "hi_ppm": int(hi),
                        "groups": z["groups"],
                        "cluster_lo": z["lo_ppm"],
                        "cluster_hi": z["hi_ppm"],
                    }
                )
        for p in controls:
            x = results[p]
            changes.append(
                dict(
                    support=tag,
                    control=p,
                    n=joint.size,
                    **moves(x, joint),
                    lost_side=int(np.sum((x >= 3) & (joint < 3))),
                    new_side=int(np.sum((x < 3) & (joint >= 3))),
                    joint_only=int(np.sum((x < 4) & (joint == 4))),
                    other_only=int(np.sum((x == 4) & (joint < 4))),
                )
            )
    if not first:
        out["intmetric_effects.csv"] = effects
    out["intmetric_changes.csv"] = changes
    return out


def run(root, paired, refs, first, published):
    private(root)
    sources = {
        **SOURCES,
        "typed_repeat_grade": "repeat_typed_grade",
        "ordered_instructions": "audit_ordered_instructions",
        "ordered_amounts": "audit_ordered_amounts",
        "interval_predictions": "predict_interval_neighbors",
    }
    src = {k: inputs(root / k, "all", v) for k, v in sources.items()}
    seals = {k: digest(root / k / "all/done.json") for k in src}
    meta = src["ordered_instructions"][0]
    blind = src["interval_predictions"][0]
    if (
        seals["interval_predictions"] != SEALED
        or blind["origin"] != {k: seals[k] for k in SOURCES}
        or meta["paired"] != digest(paired / "paired.json")
        or meta["refs"] != digest(refs)
        or blind["paired"] != meta["paired"]
        or any(
            meta["inputs"][k] != seals[k]
            for k in (
                "typed_draw",
                "typed_repeat_draw",
                "regional_draw",
                "typed_repeat_grade",
            )
        )
    ):
        raise ValueError("Changed study")
    record = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                *sources.values(),
                "audit_realized_graphs",
                "compare_visible_repairs",
                "grade_typed_links",
                "cluster_plan_rules",
                "summarize_visual_mates",
                "score_coupled_images",
                "score_rule_recovery",
                "score_stitch_program",
                "stitch_topology",
                "marginal_draw",
            )
        ),
        "inputs": seals,
        "paired": meta["paired"],
        "refs": meta["refs"],
    }
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        ids = {k: f[name] for k, (_, f) in src.items()}
        a, b, d, _, g, old, limits, pred = [
            checked(root / k, f, i) for k, (_, f) in src.items()
        ]
        if (
            pred["input"] != {k: ids[k] for k in SOURCES}
            or old["input"][2] != ids["typed_repeat_grade"]
            or any(old[k] != limits[k] or old[k] != g[k] for k in ("novel", "unseen"))
        ):
            raise ValueError("Wrong case")
        rows.append(
            {
                "rank": i,
                "input": ids,
                "group": g["group"],
                "novel": g["novel"],
                "unseen": g["unseen"],
                "results": evaluate(truth[i - 1], plans(a, b, d), pred, old, limits),
            }
        )
        if i % 100 == 0:
            print(i, flush=True)
    out = root / "interval_grade"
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
