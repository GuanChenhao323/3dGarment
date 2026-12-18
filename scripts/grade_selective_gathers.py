"""Replay blind design choices on the same independently scored projections."""

import argparse
from math import comb
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_exempt_seams import LOOKUP
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from selective_gathers import GATES, PLAN, SPEC
from summarize_visual_mates import interval

CHOICES = "e48354b1105c3c1a718aa7a2728321b85643036cffcecd6f40ae3847d0131240"
GRADE = "6f74dc967360abf552edbf8e8e5c3adcadfae0eda884f579d612478569580032"
CONTROLS = ("emitted", "add_ease")
METHODS = (*CONTROLS, *GATES)
KEYS = ("t2", "verified", "repair", "harm", "iou_ppm", "f1_ppm")


def exact(gain, loss):
    n = gain + loss
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(gain, loss) + 1)) / 2**n)


def evaluate(v, s, ref):
    if (
        v["feasible"] != ref["own"]
        or v["rejected"] != ref["generation_rejected"]
        or any(s["emitted"][k] != ref[k] for k in KEYS)
    ):
        raise ValueError("Wrong self-check or grade")
    if not v["different"] and any(s["emitted"][k] != s["add_ease"][k] for k in KEYS):
        raise ValueError("Equal coordinates, unequal scores")
    if v["both"] != v["agreement"] * v["feasible"]:
        raise ValueError("Wrong conjunction")
    stratum = (
        "rejected" if v["rejected"] else "complete" if ref["complete"] else "partial"
    )
    scores = {}
    for name in METHODS:
        full = int(not v["rejected"] and (name == "emitted" or v.get(name, 0)))
        r = s["emitted" if full else "add_ease"]
        scores[name] = {k: r[k] for k in KEYS}
        scores[name].update(
            full=full, changed=v["different"] * full, affected=int(r["harm"] > 0)
        )
    return {
        "stratum": stratum,
        "different": v["different"],
        "gathers": int(v["gathers"] > 0),
        "mask": s["mask"]["verified"],
        "rule": ref["full_rule"],
        "own": ref["own"],
        "joint": ref["joint"],
        "scores": scores,
    }


def summaries(rows):
    if len(rows) != 500:
        raise ValueError("Wrong denominator")
    totals = []
    effects = []
    changes = []
    for group in ("all", "complete", "partial", "rejected"):
        part = [x for x in rows if group == "all" or x["stratum"] == group]
        if not part:
            raise ValueError("Missing stratum")
        for name in METHODS:
            vals = [v["scores"][name] for v in part]
            stats = {k: sum(x[k] for x in vals) for k in vals[0]}
            for k in ("iou_ppm", "f1_ppm"):
                stats[k] = round(stats[k] / len(part))
            totals.append(
                {
                    "group": group,
                    "method": name,
                    "n": len(part),
                    "with_gather": sum(x["gathers"] for x in part),
                    "distinct": sum(x["different"] for x in part),
                    **stats,
                }
            )
    for control in CONTROLS:
        for m in GATES:
            diff = np.array(
                [
                    [
                        (v["scores"][m][k] - v["scores"][control][k])
                        / (1e6 if k.endswith("_ppm") else 1)
                        for k in KEYS
                    ]
                    for v in rows
                ]
            )
            for k, x, (mean, lo, hi) in zip(KEYS, diff.T, interval(diff), strict=True):
                effects.append(
                    {
                        "method": m,
                        "control": control,
                        "metric": k,
                        "higher": int((x > 0).sum()),
                        "lower": int((x < 0).sum()),
                        "mean_ppm": int(mean),
                        "lo_ppm": int(lo),
                        "hi_ppm": int(hi),
                    }
                )
    for other in ("mask", "add_ease"):
        for direction in ("gain", "loss"):
            target = 1 if direction == "gain" else -1
            sub = [
                v
                for v in rows
                if v["scores"]["emitted"]["verified"]
                - (v["mask"] if other == "mask" else v["scores"][other]["verified"])
                == target
            ]
            changes.append(
                {
                    "control": other,
                    "direction": direction,
                    "n": len(sub),
                    **{k: sum(v[k] for v in sub) for k in ("rule", "own", "joint")},
                    **{
                        m: sum(v["scores"][m]["verified"] for v in sub) for m in METHODS
                    },
                }
            )
    decision = []
    full = totals[0]
    for r in totals[2:5]:
        n = r["method"]
        loss = next(
            t["lower"]
            for t in effects
            if t["control"] == "emitted"
            and t["method"] == n
            and t["metric"] == "verified"
        )
        decision.append(
            {
                "method": n,
                "lost": loss,
                "harm_ok": int(2 * r["harm"] <= full["harm"]),
                "t2_ok": int(r["t2"] >= full["t2"]),
                "pass": int(
                    not loss and 2 * r["harm"] <= full["harm"] and r["t2"] >= full["t2"]
                ),
            }
        )
    return {
        "selective_scores.csv": totals,
        "selective_effects.csv": effects,
        "selective_changes.csv": changes,
        "selective_decision.csv": decision,
        "selective_exact.csv": [
            {
                "control": a["control"],
                "gain": a["n"],
                "loss": b["n"],
                "exact_ppm": round(1e6 * exact(a["n"], b["n"])),
            }
            for a, b in zip(changes[::2], changes[1::2], strict=True)
        ],
    }


def run(root, lookup, first, published):
    private(root)
    choices = root / "selective_gathers"
    grade = root / "exempt_grade"
    out = root / "selective_grade"
    a, af = inputs(choices, "all", "selective_gathers")
    b, bf = inputs(grade, "all", "grade_exempt_seams")
    c, cf = inputs(lookup, "all", "grade_stitch_addresses")
    if [digest(x / "all/done.json") for x in (choices, grade, lookup)] != [
        CHOICES,
        GRADE,
        LOOKUP,
    ] or not (
        a["spec"] == digest(SPEC)
        and a["plans"] == b["pred"] == PLAN
        and b["lookup"] == LOOKUP
    ):
        raise ValueError("Wrong study")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **a["helpers"],
            **b["helpers"],
            **c["helpers"],
            **signature(
                (
                    "selective_gathers",
                    "grade_exempt_seams",
                    "summarize_visual_mates",
                    "check_plan_evidence",
                )
            ),
        },
        "seals": [CHOICES, GRADE, LOOKUP],
    }
    if not first:
        old, idx = inputs(out, "all" if published else "first", Path(__file__).stem)
        if old != meta:
            raise ValueError("Different audit")
    rows = []
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        v = checked(choices, af, i)
        g = checked(grade, bf, i)
        prior = checked(lookup, cf, i)
        if v["input"] != [g["input"][0], prior["input"]] or g["input"][1] != cf[name]:
            raise ValueError("Different input")
        metrics = evaluate(v, g["scores"], prior["results"]["program_emitted"])
        r = {"rank": i, "input": [af[name], bf[name], cf[name]], **metrics}
        if (
            not first
            and (published or i <= 8)
            and checked(out, idx, i) != {**r, "source": digest(out / "protocol.json")}
        ):
            raise ValueError("Grade drift")
        rows.append(r)
    tables = {} if first else summaries(rows)
    if published:
        for name, t in tables.items():
            if (
                not render(t)
                == (out / "all" / name).read_bytes()
                == (Path("reports") / name).read_bytes()
            ):
                raise ValueError("Table drift")
        print("Verified selective execution")
        return
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    sig = digest(out / "protocol.json")
    files = {}
    for r in rows:
        name = f"case_{r['rank']:03d}.json"
        record_json(out / name, {"source": sig, **r})
        files[name] = digest(out / name)
    finish(out, "first" if first else "all", files, tables)
    for name in tables:
        print(name, digest(out / "all" / name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "lookup"):
        parser.add_argument(k, type=Path)
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))
