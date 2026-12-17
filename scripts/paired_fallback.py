"""Audit unmatched equality fallback sensitivity on sealed paired 8B development predictions."""

import argparse
import csv
from pathlib import Path

from bound_paired_assignments import DRAW, LOOK
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked as case
from marginal_draw import seal
from paired_controls import references
from paired_endpoint import DEVELOPMENT, locked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_stitch_program import ERRORS, checked, matched_ops, parse_output, reference
from seam_fragments import signature
from select_by_draft import predictions
from t2_reversal import summarize

from sewable.eval.sewability import intent_transfer, t2_from_report

PRED = "program_emitted"
ARMS = {
    "geometry": ("raw", "equal", "procedure"),
    "program": ("equal", "procedure", "emitted"),
}
FIELDS = (
    "rejected",
    "complete",
    "t2",
    "strict",
    "fallback_only",
    "sensitivity",
    "missing",
    "structural",
    "matched",
    "both",
)
SUPPORT = ("all", "neither", "control", "emitted", "both")


def score(q, g, matched, keys):
    report, valid, seen = checked(q, g)
    missing = not matched or keys != seen
    failed = seen - valid
    structural = any(
        r["status"] == "fail"
        and (
            r["level"] == "T0"
            or (
                r["level"] == "T2"
                and r["check"] not in ("seam_length", "gather_ratio", "ease_ratio")
            )
        )
        for r in report["items"]
    )
    causes = summarize(failed & matched, failed - matched, structural, missing)
    t2 = int(not missing and t2_from_report(report))
    if t2 != int(not (missing or structural or failed)):
        raise ValueError("Inconsistent failure assignment")
    return {**causes, "t2": t2, "sensitivity": t2 + causes["fallback_only"]}


def evaluate(d, old, truth, arm, text, raw):
    item = d["drawings"][arm]
    methods = ARMS[arm]
    controls = {k: old["results"][arm + "_" + k] for k in methods if k != "raw"}
    if "raw" in methods:
        controls["raw"] = {
            **{k: int(raw[k]) for k in ("complete", "t2", "strict", "matched")},
            "generation_rejected": int(raw["status"] == "generation_rejected"),
        }
    try:
        p = parse_output(text, arm)[0]
    except ERRORS as exc:
        if item != {"invalid": str(exc)} or any(
            not s["generation_rejected"] or s["t2"] or s["strict"] or s["complete"]
            for s in controls.values()
        ):
            raise ValueError("Changed rejection") from exc
        return {
            arm + "_" + k: {**dict.fromkeys(FIELDS, 0), "rejected": 1} for k in methods
        }
    g, info = intent_transfer(p, *truth)
    matched = {pair(*op[1:3]) for op in matched_ops(g)}
    keys = {pair(s.a, s.b) for s in p.stitches}
    if (
        info["per_stitch"] != old["proof"][arm]["initial"]
        or info["n_declared"]
        or len(keys) != len(p.stitches)
        or len(matched) != info["n_gt_match"]
    ):
        raise ValueError("Changed assignment")
    complete = int(0 < len(keys) == len(matched) == len(truth[0].stitches))
    scores = {}
    memo = {}
    for k, s in controls.items():
        q = p
        if k != "raw":
            v = item["variants"][k]
            if "owner" in v:
                v = item["variants"][v["owner"]]
            if v["status"] != "ok" or v["vertices"].keys() != p.panels.keys():
                raise ValueError("Invalid projection")
            q = p.copy()
            for name, panel in q.panels.items():
                panel.vertices[:] = v["vertices"][name]
                panel.sync_edges()
        addr = tuple(panel.vertices.tobytes() for panel in q.panels.values())
        if addr not in memo:
            memo[addr] = score(q, g, matched, keys)
        a = memo[addr]
        if (
            s["generation_rejected"]
            or s["matched"] != len(matched)
            or s["complete"] != complete
            or s["t2"] != a["t2"]
            or s["strict"] != complete * a["t2"]
        ):
            raise ValueError("Different paired score")
        scores[arm + "_" + k] = {
            **a,
            "complete": complete,
            "strict": s["strict"],
            "rejected": 0,
        }
    return scores


def tables(rows):
    scores = []
    pairs = []
    for k in sorted(rows[0]["scores"]):
        scores.append(
            {
                "method": k,
                "n": len(rows),
                **{f: sum(r["scores"][k][f] for r in rows) for f in FIELDS},
            }
        )
        if k == PRED:
            continue
        z = [(r["scores"][PRED], r["scores"][k]) for r in rows]
        for j, name in enumerate(SUPPORT):
            group = [
                (a, b)
                for a, b in z
                if j == 0 or 2 * a["complete"] + b["complete"] == j - 1
            ]
            for f in ("t2", "strict", "sensitivity"):
                delta = [a[f] - b[f] for a, b in group]
                pairs.append(
                    {
                        "support": name,
                        "control": k,
                        "metric": f,
                        "n": len(group),
                        "gain": delta.count(1),
                        "loss": delta.count(-1),
                        "net": sum(delta),
                        "fallback_loss": sum(
                            b["t2"] * a["fallback_only"] for a, b in group
                        ),
                        "fallback_gain": sum(
                            a["t2"] * b["fallback_only"] for a, b in group
                        ),
                    }
                )
    if len(rows) == 500:
        main = [
            (r["gain"], r["loss"])
            for r in pairs
            if r["support"] == "all" and r["control"] == "geometry_raw"
        ]
        if main[:2] != [(37, 9), (26, 12)]:
            raise ValueError("Main contrast changed")
    return {"paired_fallback_scores.csv": scores, "paired_fallback_pairs.csv": pairs}


def run(validation, draw, lookup, refs, root, first, published):
    private(root)
    parent = locked(validation / "graded.json", DEVELOPMENT)
    scores = validation / "grade/scores.csv"
    if (
        digest(scores) != parent["scores"]
        or digest(draw / "all/done.json") != DRAW
        or digest(lookup / "all/done.json") != LOOK
    ):
        raise ValueError("Wrong development records")
    _, df = inputs(draw, "all", "project_stitch_addresses")
    m, lf = inputs(lookup, "all", "grade_stitch_addresses")
    if (
        m["draw"] != digest(draw / "protocol.json")
        or m["refs"] != digest(refs)
        or m["transfer"] != digest(Path("sewable/eval/sewability.py"))
    ):
        raise ValueError("Changed references")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "t2_reversal",
                    "paired_controls",
                    "bound_paired_assignments",
                    "grade_stitch_addresses",
                    "marginal_draw",
                    "select_by_draft",
                )
            ),
        },
        "plan": digest(Path("docs/t2-8b-sensitivity.md")),
        "validation": DEVELOPMENT,
        "draw": DRAW,
        "lookup": LOOK,
        "checker": digest(Path("sewable/check/t2_seams.py")),
    }
    out = root / "paired_fallback"
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        if prev != stamp:
            raise ValueError("Changed inputs")
        rows = [case(out, idx, i) for i in range(1, 501)]
        for name, t in tables(rows).items():
            if (
                render(t) != (out / "all" / name).read_bytes()
                or render(t) != (Path("reports") / name).read_bytes()
            ):
                raise ValueError("Changed aggregate")
        print("Verified 8B fallback study")
        return
    data, text = predictions(validation)
    with scores.open(newline="") as f:
        raw = {
            int(r["rank"]): r
            for r in csv.DictReader(f)
            if r["arm"] == "geometry" and r["method"] == "raw"
        }
    ranks = PILOT if first else range(1, 501)
    truth = references([data["cases"][i - 1] for i in ranks], "val", refs)
    rows = []
    for i in ranks:
        name = f"case_{i:03d}.json"
        d = case(draw, df, i)
        old = case(lookup, lf, i)
        prompt = data["cases"][i - 1]
        if d["design"] != prompt["design_id"] or old["input"] != df[name]:
            raise ValueError("Unpaired")
        gt = reference(truth[prompt["garment_id"]])
        rec = {}
        for a in ARMS:
            rec.update(evaluate(d, old, gt, a, text[a][i - 1], raw[i]))
        rows.append({"rank": i, "input": [df[name], lf[name]], "scores": rec})
        if i % 25 == 0:
            print("replayed", i, flush=True)
    summary = tables(rows)
    seal(out, stamp, rows, first, summary)
    print(render(summary["paired_fallback_scores.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "draw", "lookup", "refs", "root"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
