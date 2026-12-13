"""Blind ease completion: separate changing the instruction from executing it."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from add_ease_instructions import READERS
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_port_stream import RULES, evaluate
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_rule_recovery import SCRIPT_NAMES, expected, materialize, score
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand

SOURCES = (*SCRIPT_NAMES, "score_rule_recovery", "add_ease_instructions")
METRICS = (
    "valid",
    "solver_failed",
    "t2",
    "verified",
    "exact_verified",
    "t1_fail",
    "over",
    "iou_ppm",
    "f1_ppm",
)
BASE = ("original", "attach", "execute")


def measure(ev, z):
    a = z["all"]
    return {
        **{k: ev[k] for k in METRICS},
        "matched": a["match"],
        "complete": a["complete"],
        "side": a["side"],
        "amount": a["three"],
        "full_side": a["full_side"],
        "full_rule": a["full_rule"],
        "joint": ev["verified"] * a["full_rule"],
        "joint_exact": ev["exact_verified"] * a["full_rule"],
        "verified_ease": ev["verified"] * z["ease"]["target"],
        **{
            "ease_" + k: z["ease"][k]
            for k in (
                "target",
                "pred",
                "match",
                "kind",
                "side",
                "one",
                "three",
                "longer",
            )
        },
    }


def grade(ref, records):
    before = records[:7]
    _, _, sg, _, struct, control, _, old, added = records
    gt = reference(ref)
    truth = expected(*gt)
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    if added["entries"]:
        entries, traces = materialize(*before)
    result = {}
    proof = {}
    cache = {}
    for m in READERS:
        ev = struct["scores"][m] if m in struct["scores"] else control["scores"][m]
        old_counts = {k: Counter(t) for k, t in old["scores"]["own"][m].items()}
        orig = measure(ev, old_counts)
        if orig["joint"] != old_counts["all"]["verified_rule"]:
            raise ValueError("Baseline changed")
        if not added["entries"]:
            if ev["valid"]:
                raise ValueError("Dropped generated design")
            result[m] = dict.fromkeys(BASE, orig)
            continue
        e = entries[m]
        add = added["entries"][m]
        codes = add["rules"]
        if any(
            a != b and (a or not b or b[0] != "ease")
            for a, b in zip(e["rules"], codes, strict=True)
        ):
            raise ValueError("Unexpected intervention")
        obj = e["drawing"]["geometry"]

        def calculate(codes, obj=obj, m=m):
            return score(
                truth, obj["stitches"], expand(obj, codes), traces[m]["correspondence"]
            )

        labels = calculate(codes)
        attach = measure(ev, labels)
        fixed = calculate(
            [["ease", c[1], 0.05] if c and c[0] == "ease" else c for c in codes]
        )
        next_ev = ev
        if add["solution"] != e["solution"]:
            key = compact([obj, add["solution"]])
            if key not in cache:
                raw, tr = evaluate(
                    ref,
                    target,
                    gt,
                    {
                        "drawing": e["drawing"],
                        "solutions": dict.fromkeys(RULES, add["solution"]),
                    },
                    sg["exact"]["plain"],
                )
                if json.loads(compact(tr["initial"])) != traces[m]:
                    raise ValueError("Changed pre-solve correspondence")
                cache[key] = (raw["program"], m)
                proof[m] = tr
            next_ev, owner = cache[key]
            if owner != m:
                proof[m] = {"owner": owner}
        executed = measure(next_ev, labels)
        if executed["ease_pred"] != add["changed"]:
            raise ValueError("Wrong ease count")
        result[m] = {
            "original": orig,
            "attach": attach,
            "execute": executed,
            "fixed_cap": measure(ev, fixed),
        }
    for group in result.values():
        group.setdefault("fixed_cap", group["original"])
    return result, proof


def report(rows):
    table = []
    diffs = []
    for tag, part in [("total", rows), ("unseen", [x for x in rows if x["unseen"]])]:
        if not part:
            continue
        for m in READERS:
            for variant in (*BASE, "fixed_cap"):
                z = [x["scores"][m][variant] for x in part]
                total = {k: sum(x[k] for x in z) for k in z[0]}
                for k in ("iou_ppm", "f1_ppm"):
                    total[k] = round(total[k] / len(part))
                table.append(
                    {
                        "support": tag,
                        "method": m,
                        "mode": variant,
                        "n": len(part),
                        **total,
                    }
                )
            for a, b in (
                ("attach", "original"),
                ("execute", "attach"),
                ("execute", "original"),
                ("attach", "fixed_cap"),
            ):
                keys = (
                    "t2",
                    "verified",
                    "full_rule",
                    "joint",
                    "ease_three",
                    "over",
                    "iou_ppm",
                    "f1_ppm",
                )
                seq = [x["scores"][m] for x in part]
                d = np.array([[r[a][k] - r[b][k] for k in keys] for r in seq])
                for k, vec, ci in zip(keys, d.T, interval(d), strict=True):
                    if not vec.any() and k not in ("verified", "joint"):
                        continue
                    diffs.append(
                        {
                            "support": tag,
                            "method": m,
                            "left": a,
                            "right": b,
                            "metric": k,
                            "n": len(part),
                            "increased": int((vec > 0).sum()),
                            "decreased": int((vec < 0).sum()),
                            "sum": int(vec.sum()),
                            "mean_micro": ci[0],
                            "lo_micro": ci[1],
                            "hi_micro": ci[2],
                        }
                    )
    return {"ease.csv": table, "contrasts.csv": diffs}


def run(paired, refs, roots, out, first):
    part = "first" if first else "all"
    meta, locks = zip(
        *(
            inputs(p, part if n == SOURCES[-1] else "all", n)
            for p, n in zip(roots, SOURCES, strict=True)
        ),
        strict=True,
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[-1]["paired"] != digest(paired / "paired.json")
        or meta[-2]["refs"] != digest(refs)
        or meta[-2]["inputs"] != [digest(p / "all/done.json") for p in roots[:7]]
    ):
        raise ValueError("Wrong source")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[4]["helpers"],
                **signature((*SOURCES, "grade_port_stream", "run_free_boundary")),
            },
            "inputs": [digest(p / "protocol.json") for p in roots],
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None
    if not first:
        _, pilot = inputs(out, "first", "grade_added_ease")
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        data = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        hh = [h[f] for h in locks]
        if data[-2]["input"] != hh[:7] or data[-1]["input"][1:4] != [
            hh[j] for j in (1, 6, 3)
        ]:
            raise ValueError("Changed inputs")
        dest = out / f
        scores, tr = grade(ref, data)
        row = {
            "source": stamp,
            "rank": i,
            "input": hh,
            "unseen": data[4]["unseen"],
            "scores": scores,
        }
        record_json(dest, json.loads(compact({**row, "proof": tr})))
        files[f] = digest(dest)
        if i <= 8 and pilot is not None and files[f] != pilot[f]:
            raise ValueError("First results changed")
        rows.append(row)
        if i % 25 == 0:
            print(i, flush=True)
    finish(out, part, files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paired", type=Path)
    ap.add_argument("refs", type=Path)
    ap.add_argument("roots", type=Path, nargs=len(SOURCES))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
