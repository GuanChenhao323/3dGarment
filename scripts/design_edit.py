"""Disentangle recovery of instructions from exact agreement on all panel edits."""

import argparse
import math
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from seam_fragments import signature
from summarize_visual_mates import interval

SOURCES = {
    "edit_support": "grade_edit_support",
    "panel_screen": "screen_panel_edits",
    "audit_ease": "audit_joint_ease",
}
MAIN = "interval_main"
ARMS = (
    MAIN,
    "ease_count_main",
    "separate",
    "categorical_main",
    "measured_main",
    "histogram_main",
    "interval",
)


def outcome(verified, joint, answers, truth):
    if len(answers) != len(truth) or bool(truth) != bool(verified) or joint > verified:
        raise ValueError("Inconsistent eligibility")
    false = int(any(a and not b for a, b in zip(answers, truth, strict=True)))
    miss = int(any(b and not a for a, b in zip(answers, truth, strict=True)))
    complete = int(verified and not (false or miss))
    return {
        "behavior": complete,
        "joint": joint,
        "intersection": joint * complete,
        "false": false,
        "miss": miss,
        "active_pass": complete * int(any(truth)),
    }


def measure(d, sig):
    s, p, a = (d[k] for k in SOURCES)
    if (
        s["graph"] != p["graph"]
        or s["input"]["panel_screen"] != sig["panel_screen"]
        or p["input"]["audit_ease"] != sig["audit_ease"]
    ):
        raise ValueError("Unpaired")
    edits = s["edits"]
    for x, y in zip(edits, p["edits"], strict=True):
        if x["allowed"] != y["allowed"] or any(
            x["approvals"][k] != v
            for k, v in y["approvals"].items()
            if k in x["approvals"]
        ):
            raise ValueError("Changed grading")
    truth = [x["allowed"] for x in edits]
    scores = {}
    for k in ARMS:
        r = a["scores"][k.removesuffix("_main")]
        scores[k] = outcome(
            r["verified"], r["joint"], [x["approvals"][k] for x in edits], truth
        )
    return {
        "graph": s["graph"],
        "verified": int(bool(edits)),
        "edits": len(edits),
        "allowed": sum(truth),
        "scores": scores,
    }


def sign(pos, neg):
    n = pos + neg
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(pos, neg) + 1)) / 2**n)


def contrast(rows, control):
    def delta(r, t):
        return r["scores"][MAIN][t] - r["scores"][control][t]

    x = np.array([[delta(r, "behavior")] for r in rows])
    ((mean, lo, hi),) = interval(x)
    (t,) = cluster([r["graph"] for r in rows], x)
    if t["delta_ppm"] != mean:
        raise ValueError("Inconsistent paired means")
    p = sign(t["positive"], t["negative"])
    false = sum(delta(r, "false") for r in rows)
    return {
        "control": control,
        "gain": int(sum(x[:, 0] > 0)),
        "loss": int(sum(x[:, 0] < 0)),
        "delta_ppm": mean,
        "lo_ppm": lo,
        "hi_ppm": hi,
        "groups": t["groups"],
        "graph_lo": t["lo_ppm"],
        "graph_hi": t["hi_ppm"],
        "positive": t["positive"],
        "negative": t["negative"],
        "sign_p_ppm": round(1e6 * p),
        "extra_false": false,
        "pass": int(lo > 0 and t["lo_ppm"] > 0 and p < 0.05 and false <= 0),
    }


def tables(rows):
    good = [r for r in rows if r["verified"]]
    scores = []
    for k in ARMS:
        totals = {t: sum(r["scores"][k][t] for r in rows) for t in rows[0]["scores"][k]}
        scores.append(
            {
                "method": k,
                "inputs": len(rows),
                "verified": len(good),
                "active": sum(r["allowed"] > 0 for r in rows),
                **totals,
            }
        )
    data = {"design_edit_scores.csv": scores}
    if len(rows) == 500:
        if (
            len(good),
            sum(r["edits"] for r in rows),
            sum(r["allowed"] for r in rows),
            len({r["graph"] for r in good}),
        ) != (115, 2432, 555, 55):
            raise ValueError("Changed cohort")
        data["design_edit_pairs.csv"] = [
            {"support": label, **contrast(g, k)}
            for label, g in (("all", rows), ("verified", good))
            for k in ARMS[1:]
        ]
        grid = []
        for a in (0, 1):
            for b in (0, 1):
                cases = [
                    r
                    for r in good
                    if r["scores"][MAIN]["joint"] == a
                    and r["scores"]["ease_count_main"]["joint"] == b
                ]
                z = [
                    (
                        r["scores"][MAIN]["behavior"],
                        r["scores"]["ease_count_main"]["behavior"],
                    )
                    for r in cases
                ]
                grid.append(
                    {
                        "interval": a,
                        "control": b,
                        "parents": len(cases),
                        "gain": z.count((1, 0)),
                        "loss": z.count((0, 1)),
                        "both": z.count((1, 1)),
                        "neither": z.count((0, 0)),
                    }
                )
        data["design_edit_transitions.csv"] = grid
    return data


def run(root, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    for m, _ in src.values():
        if any(
            digest(root / k / "all/done.json") != v for k, v in m["sources"].items()
        ):
            raise ValueError("Changed upstream")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "sources": hashes,
        "plan": digest(Path("docs/design-edit-audit.md")),
        "helpers": signature(
            (
                *SOURCES.values(),
                "cluster_plan_rules",
                "summarize_visual_mates",
                "marginal_draw",
            )
        ),
    }
    out = root / "design_edit"
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: z[name] for k, (_, z) in src.items()}
        items = {k: checked(root / k, z, i) for k, (_, z) in src.items()}
        rows.append({"rank": i, "input": sig, **measure(items, sig)})
    data = tables(rows)
    if published:
        old, idx = inputs(out, "all", Path(__file__).stem)
        if old != stamp or any(
            checked(out, idx, r["rank"])
            != {**r, "source": digest(out / "protocol.json")}
            for r in rows
        ):
            raise ValueError("Changed record")
        for k, t in data.items():
            if (
                render(t) != (out / "all" / k).read_bytes()
                or render(t) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed table")
        print("Verified design edits")
        return
    seal(out, stamp, rows, first, data)
    for t in data.values():
        print(render(t).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
