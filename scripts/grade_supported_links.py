"""Assess frozen filtered drawings with the original full paired evaluator."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_exempt_seams import LOOKUP
from grade_stitch_addresses import assess
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from project_stitch_addresses import ARMS
from project_supported_links import PRED, SPEC, policies
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

PLAN = "a6d63b576baaa0b8482a937dbfe62102abf564f94a3048d7b1dc3ab0ba580777"
LINKS = "99625a10bbc7470d930a5ae077a15e56a1939c2f123666a6a3bbcd4cde95b499"
METHODS = tuple(a + "_" + k for a in ARMS for k in policies(a))
METRICS = (
    "generation_rejected",
    "solver_failed",
    "no_match",
    "n_gt",
    "n_pred",
    "matched",
    "complete",
    "t2",
    "strict",
    "t1_fail",
    "verified",
    "full_rule",
    "own",
    "joint",
    "repair",
    "harm",
    "iou_ppm",
    "f1_ppm",
)
FIELDS = ("t2", "strict", "verified", "joint", "iou_ppm", "f1_ppm")


def compare(seq, left, right):
    differences = np.array(
        [
            [(x[k] - y[k]) / (1e6 if k.endswith("_ppm") else 1) for k in FIELDS]
            for x, y in seq
        ]
    )
    return [
        {
            "method": left,
            "control": right,
            "metric": k,
            "gain": int((c > 0).sum()),
            "loss": int((c < 0).sum()),
            "mean_ppm": int(mean),
            "lo_ppm": int(lo),
            "hi_ppm": int(hi),
        }
        for k, c, (mean, lo, hi) in zip(
            FIELDS, differences.T, interval(differences), strict=True
        )
    ]


def switches(old, new):
    return {
        "t2_gain": int(new["t2"] > old["t2"]),
        "t2_loss": int(new["t2"] < old["t2"]),
        "gain_incomplete": int(new["t2"] > old["t2"] and not new["complete"]),
        "gain_complete": int(new["t2"] > old["t2"] and new["complete"]),
        "gain_verified": int(new["t2"] > old["t2"] and new["verified"]),
        "new_match": int(new["complete"] > old["complete"]),
        "new_match_t2": int(new["complete"] > old["complete"] and new["t2"]),
        "new_match_verified": int(
            new["complete"] > old["complete"] and new["verified"]
        ),
        "verified_gain": int(new["verified"] > old["verified"]),
        "verified_loss": int(new["verified"] < old["verified"]),
        "verified_gain_joint": int(new["verified"] > old["verified"] and new["joint"]),
    }


def tables(rows):
    scores = []
    changes = []
    effects = []
    for tag, n in (("all", 500), ("unseen", 111)):
        part = [r for r in rows if tag == "all" or r["unseen"]]
        if len(part) != n:
            raise ValueError("Support drift")
        for m in METHODS:
            for source in ("old", "named"):
                t = {k: sum(r[source][m][k] for r in part) for k in METRICS}
                for k in ("iou_ppm", "f1_ppm"):
                    t[k] = round(t[k] / n)
                if t["generation_rejected"] + t["solver_failed"] + t["t2"] > n:
                    raise ValueError("Invalid failures")
                scores.append(dict(support=tag, method=m, policy=source, n=n, **t))
            moves = [switches(r["old"][m], r["named"][m]) for r in part]
            changes.append(
                dict(
                    support=tag,
                    method=m,
                    n=n,
                    **{k: sum(t[k] for t in moves) for k in moves[0]},
                )
            )
            if tag == "all":
                effects += compare(
                    [(r["named"][m], r["old"][m]) for r in part], m, "old_" + m
                )
    for control in ("program_procedure", "geometry_procedure", "program_equal"):
        effects += compare(
            [(r["named"]["program_emitted"], r["named"][control]) for r in rows],
            "program_emitted",
            control,
        )
    return {
        "named8_scores.csv": scores,
        "named8_switches.csv": changes,
        "named8_effects.csv": effects,
    }


def grade(plans, base, structure, ref):
    old = {m: {k: base["results"][m][k] for k in METRICS} for m in METHODS}
    new = old.copy()
    proof = {}
    for arm, item in plans["arms"].items():
        record = structure["arms"][arm]
        change = record["scores"]["named"]
        if bool(item) != bool(change["changed"]):
            raise ValueError("Changed proposal")
        if item:
            results, evidence = assess(
                item["text"], arm, item["drawing"], reference(ref)
            )
            proof[arm] = evidence
            for k, v in results.items():
                name = arm + "_" + k
                if v["generation_rejected"] or v["relation_rejected"]:
                    raise ValueError("Invalid selection")
                new[name] = {t: v[t] for t in METRICS}
        for k in policies(arm):
            name = arm + "_" + k
            x = old[name]
            y = new[name]
            if not (
                x["generation_rejected"] == record["rejected"]
                and x["complete"] == change["original"]
                and y["n_pred"]
                == x["n_pred"] - change["removed_right"] - change["removed_wrong"]
                and y["matched"] == x["matched"] - change["removed_right"]
                and y["complete"] == change["complete"]
                and y["n_gt"] == x["n_gt"]
                and y["joint"] <= y["verified"] <= y["strict"] <= y["complete"]
            ):
                raise ValueError("Initial pairing changed")
    return {"old": old, "named": new, "proof": proof}


def run(root, data, refs, lookup, first, published):
    private(root)
    plan = root / "named8_plans"
    structure = root / "stitch_source"
    out = root / "named8_grade"
    a, af = inputs(plan, "all", "project_supported_links")
    b, bf = inputs(lookup, "all", "grade_stitch_addresses")
    c, cf = inputs(structure, "all", "score_stitch_edits")
    if not (
        [digest(x / "all/done.json") for x in (plan, lookup, structure)]
        == [PLAN, LOOKUP, LINKS]
        and a["spec"] == digest(SPEC)
        and a["pred"] == PRED == c["inputs"][0]
        and b["refs"] == digest(refs)
        and b["metrics"] == digest(Path("sewable/eval/metrics.py"))
        and b["transfer"] == digest(Path("sewable/eval/sewability.py"))
    ):
        raise ValueError("Different study")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "inputs": [PLAN, LOOKUP, LINKS, digest(data / "paired.json"), digest(refs)],
        "helpers": {
            **a["helpers"],
            **b["helpers"],
            **c["helpers"],
            **signature(
                (
                    "project_supported_links",
                    "score_stitch_edits",
                    "grade_stitch_addresses",
                    "summarize_visual_mates",
                    "check_plan_evidence",
                )
            ),
        },
    }
    if not first:
        before, idx = inputs(out, "all" if published else "first", Path(__file__).stem)
        if before != meta:
            raise ValueError("Changed archive")
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    sig = digest(out / "protocol.json")
    refs_by_id = cohort(data, refs)
    files = {}
    rows = []
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        v = checked(plan, af, i)
        base = checked(lookup, bf, i)
        s = checked(structure, cf, i)
        if v["input"] != [s["input"][0], base["input"]]:
            raise ValueError("Unpaired proposal")
        fields = {
            "rank": i,
            "source": sig,
            "input": [af[name], bf[name], cf[name]],
            "unseen": s["unseen"],
        }
        if published and i > 8:
            r = checked(out, idx, i)
            if any(r[k] != t for k, t in fields.items()) or any(
                r["old"][m][k] != base["results"][m][k]
                for m in METHODS
                for k in METRICS
            ):
                raise ValueError("Original grade drift")
        else:
            r = json.loads(compact({**fields, **grade(v, base, s, refs_by_id[i - 1])}))
            if not first and i <= 8 and checked(out, idx, i) != r:
                raise ValueError("Pilot drift")
            record_json(out / name, r)
        files[name] = digest(out / name)
        rows.append({k: r[k] for k in ("unseen", "old", "named")})
        if i % 25 == 0:
            print("scored", i, flush=True)
    t = {} if first else tables(rows)
    if published:
        for name, v in t.items():
            if (
                not render(v)
                == (out / "all" / name).read_bytes()
                == (Path("reports") / name).read_bytes()
            ):
                raise ValueError("Table drift")
        print("Replayed pilot, checked archives and reproduced paired tables")
        return
    finish(out, "first" if first else "all", files, t)
    for name in t:
        print(name, digest(out / "all" / name))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "data", "refs", "lookup"):
        ap.add_argument(k, type=Path)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--first", action="store_true")
    group.add_argument("--published", action="store_true")
    run(**vars(ap.parse_args()))
