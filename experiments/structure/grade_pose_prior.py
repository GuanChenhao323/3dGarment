"""Score the sealed pose-conditioned contour changes under the original evaluator."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from paired_endpoint import locked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from project_stitch_addresses import answers
from score_coupled_images import cohort
from score_stitch_program import ERRORS, matched_ops, parse_output, reference
from score_stitch_program import checked as check
from seam_fragments import signature
from solve_local_seam_graph import residual
from summarize_visual_mates import interval

from experiments.structure import evaluate_walk as base
from experiments.structure import predict_pose_prior as model
from sewable.eval.metrics import panel_iou_cd, stitch_f1
from sewable.eval.sewability import intent_transfer, t2_from_report

POSE = "7e0bf1a11fb8137e66069637b117ad328d756d874322680650de3a6516c5151e"
SPEC = model.SPEC
STUDY = "grade_pose_prior"
MODES = ("raw", *model.MODES)
FIELDS = (
    "rejected",
    "matched",
    "complete",
    "cut",
    "over",
    "t2",
    "clean",
    "iou",
    "f1",
    "supported",
    "neighbors",
    "different",
    "moved",
)
PAIRS = (
    ("shape", "raw"),
    ("pose", "raw"),
    ("shift", "raw"),
    ("pose", "shape"),
    ("pose", "shift"),
)
TESTS = ("complete", "clean", "cut", "t2", "iou", "f1")


def score(p, gt, truth):
    geom = panel_iou_cd(p, gt)
    f = stitch_f1(p, gt, matching=geom)
    mapping, info = intent_transfer(p, gt, truth, matching=geom)
    ops = matched_ops(mapping)
    if info["n_declared"] or len(ops) != info["n_gt_match"] or len(ops) > f["tp"]:
        raise ValueError("Correspondence")
    report, _, seen = check(p, mapping)
    t2 = int(bool(ops) and len(seen) == len(p.stitches) and t2_from_report(report))
    cut = int(report["summary"]["T1"]["status"] == "fail")
    complete = int(0 < len(ops) == len(gt.stitches) == len(p.stitches))
    pairs = [r for r in mapping.constraints if r.meta.get("source") == "gt_match"]
    bad = {}
    for r in pairs:
        a = r.args
        op = [r.type, a["a"], a["b"]]
        if r.type != "seam_equal":
            op.append(a["r" if r.type == "gather" else "r_max"])
        key = json.dumps([r.meta["stitch"], r.meta["gt_edges"]], separators=(",", ":"))
        bad[key] = int(residual(p, op) > 3)
    if len(bad) != len(ops):
        raise ValueError("Duplicate seam")
    over = sum(bad.values())
    return {
        "matched": len(ops),
        "complete": complete,
        "cut": cut,
        "over": over,
        "t2": t2,
        "clean": int(complete and t2 and not cut and not over),
        "iou": round(geom["iou_mean"] * 1e6),
        "f1": round(f["f1"] * 1e6),
        "bad": bad,
    }


def restore(p, delta):
    q = p.copy()
    for k, b in delta.items():
        v = q.panels[k]
        x = np.array(b, float)
        if (
            x.shape != v.vertices.shape
            or not np.abs(x).sum(axis=1).max() <= 3.000001
            or not np.allclose(x.sum(axis=0), 0, atol=1e-7)
        ):
            raise ValueError("Invalid motion")
        v.vertices[:] = v.vertices + x
        v.sync_edges()
    return q


def assess(text, arm, raw, target, label):
    out = {}
    try:
        p = parse_output(text, arm)[0]
    except ERRORS as exc:
        if raw != {"invalid": str(exc)} or label["original"]:
            raise ValueError("Rejection drift") from exc
        return {
            m: {**dict.fromkeys(FIELDS, 0), "bad": {}, "rejected": 1} for m in MODES
        }
    cache = {}
    for mode in MODES:
        s = raw["shape"]
        b = raw.get(mode, {})
        if mode != "raw" and set(s) != set(b):
            raise ValueError("Different support")
        delta = {k: v["delta"] for k, v in b.items()}
        moved = sum(np.abs(v).max() > 1e-7 for v in delta.values())
        token = json.dumps(delta, sort_keys=True)
        if token not in cache:
            cache[token] = score(restore(p, delta) if delta else p, *target)
        neighbors = sum(v["neighbors"] != s[k]["neighbors"] for k, v in b.items())
        different = sum(
            np.abs(np.subtract(v["delta"], s[k]["delta"])).max() > 1e-7
            for k, v in b.items()
        )
        out[mode] = {
            **cache[token],
            "rejected": 0,
            "supported": len(b),
            "neighbors": neighbors,
            "different": int(different),
            "moved": int(moved),
        }
    if out["raw"]["complete"] != label["original"]:
        raise ValueError("Changed baseline")
    return out


def transitions(a, b):
    common = a.keys() & b.keys()
    return (
        len(common),
        sum(a[k] < b[k] for k in common),
        sum(a[k] > b[k] for k in common),
    )


PRED = "5041d84b5fcc2a7d360c5e82f2e702bd028d909392031c89b0ad66b63e3dde4e"


def tables(rows):
    totals = []
    diff = []
    for arm in model.ARMS:
        for sub in ("all", "unseen", "blocked"):
            seq = [
                r[arm]
                for r in rows
                if sub == "all"
                or (r["unseen"] if sub == "unseen" else r["blocked"][arm])
            ]
            meta = {"drawing": arm, "subset": sub, "n": len(seq)}
            for m in MODES:
                sums = {f: sum(z[m][f] for z in seq) for f in FIELDS}
                for f in ("iou", "f1"):
                    sums[f] = round(sums[f] / len(seq))
                totals.append({**meta, "method": m, **sums})
            for m, c in PAIRS:
                pairs = [(z[m], z[c]) for z in seq]
                common, repair, harm = map(
                    sum,
                    zip(
                        *(transitions(a["bad"], b["bad"]) for a, b in pairs),
                        strict=True,
                    ),
                )
                d = np.array(
                    [
                        [
                            (a[f] - b[f]) / (1e6 if f in ("iou", "f1") else 1)
                            for f in TESTS
                        ]
                        for a, b in pairs
                    ]
                )
                ci = interval(d) if sub == "all" else [("na",) * 3] * len(TESTS)
                for j, f in enumerate(TESTS):
                    mean, lo, hi = ci[j]
                    diff.append(
                        {
                            **meta,
                            "method": m,
                            "control": c,
                            "metric": f,
                            "up": int(sum(d[:, j] > 0)),
                            "down": int(sum(d[:, j] < 0)),
                            "ppm": mean,
                            "lo": lo,
                            "hi": hi,
                            "common": common,
                            "repair": repair,
                            "harm": harm,
                        }
                    )
    return {"pose_prior.csv": totals, "pose_prior_changes.csv": diff}


def run(root, paired, refs, validation, published):
    private(root)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    source = root / model.STUDY
    labels = root / "panel_pose"
    src = locked(source / "all/done.json", PRED)
    lab = locked(labels / "all/done.json", POSE)
    cases, texts, seal = answers(paired, validation, False)
    targets = cohort(paired, refs)
    for d, t in ((source, src), (labels, lab)):
        if (
            digest(d / "protocol.json") != t["source"]
            or read(d / "protocol.json")["validation"] != seal
        ):
            raise ValueError("Different archive")
    if read(labels / "protocol.json")["reference"] != digest(refs) or read(
        source / "protocol.json"
    )["spec"] != digest(SPEC):
        raise ValueError("Different target or protocol")
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "prediction": PRED,
        "validation": seal,
        "diagnostic": POSE,
        "reference": digest(refs),
        "helpers": signature(
            (
                "project_stitch_addresses",
                "score_stitch_program",
                "solve_local_seam_graph",
                "summarize_visual_mates",
            )
        ),
        "metrics": digest(Path("sewable/eval/metrics.py")),
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    for part, n in (("first", 8), ("all", 500)):
        if published:
            base.check(out, part)
        if part == "all":
            base.check(out, "first")
        files = {}
        rows = []
        for i in range(1, n + 1):
            f = out / f"case_{i:03d}.json"
            raw = checked(source, src["files"], i)
            info = checked(labels, lab["files"], i)
            ref = targets[i - 1]
            if (
                raw["rank"] != i
                or info["rank"] != i
                or any(
                    cases[i - 1][k] != ref[k]
                    for k in ("images", "design_id", "garment_id")
                )
            ):
                raise ValueError("Bad identity")
            target = reference(ref)
            data = {
                k: assess(texts[k][i - 1], k, raw[k], target, info[k])
                for k in model.ARMS
            }
            obj = {
                **data,
                "rank": i,
                "source": digest(out / "protocol.json"),
                "unseen": info["unseen"],
                "blocked": {k: info[k]["blocked"] for k in model.ARMS},
            }
            if not published and (part == "first" or i > 8):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Different result")
            files[f.name] = digest(f)
            rows.append(obj)
            if i % 50 == 0:
                print(i, flush=True)
        reports = tables(rows) if part == "all" else {}
        if not published:
            finish(out, part, files, reports)
        base.check(out, part)
        for name, t in reports.items():
            if render(t) != (out / part / name).read_bytes() or (
                published and render(t) != Path("reports", name).read_bytes()
            ):
                raise ValueError("Stale table")
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs", "validation"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
