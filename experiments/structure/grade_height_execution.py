"""Grade new rule vectors at the same autonomous correspondence and rematch."""

import argparse
import json
from pathlib import Path

import numpy as np
import verify_typed_transfer as base
from predict_stitch_program import digest, read, record_json

from experiments.structure import execute_height as pred
from experiments.structure.grade_height_routing import HISTORY

old = pred.old
STUDY = "grade_height_execution"
EXTRA = {
    "typed_verify": "2dc58528c8d705a34d7d9f1cb400ecd6e2253fb92bda89ff0c83363a6afc9670",
    "neutral_grade": base.CONTROL,
    "regional_grade": HISTORY,
    "topology": "d48e612a65756d9ea5ccea28f962f305b02c5ffc95af220a54b630095cb68637",
}
ARMS = (*pred.ARMS, "mode", "typed", "equal", "raw")


def identify(rules, solutions):
    if rules.keys() != solutions.keys():
        raise ValueError("Missing solution")
    return {k: base.compact([v, solutions[k]]) for k, v in rules.items()}


def grade(items, sig, ref):
    new, typed, neutral, raw, history, prior, regions, top = items
    if (
        any(
            new["input"][k] != sig[k]
            for k in ("typed_transfer", "neutral_joint", "draw")
        )
        or any(history["input"][k] != sig[k] for k in base.SOURCES)
        or regions["input"][0] != new["input"]["regional_draw"]
        or raw["input"] != top["input"][0]
        or history["tags"] != prior["tags"]
        or regions["unseen"] != int("unseen" in history["tags"])
        or history["exact"] != prior["exact"]
        or history["scores"]["equal"] != prior["scores"]["equal"]
    ):
        raise ValueError("Control or input mismatch")
    d = raw["drawings"][raw["owners"]["joint"]]["free"]["drawing"]
    scores = {k: history["scores"][k] for k in ("typed", "mode", "equal")}
    scores["raw"] = prior["scores"]["raw"]
    result = {
        "group": history["exact"],
        "unseen": regions["unseen"],
        "novel": regions["novel"],
        "scores": scores,
        "computed": new.get("computed", 0),
    }
    if d["status"] != "ok":
        if (
            new.get("rejection") != d["status"]
            or not scores["raw"]["generation_rejected"]
        ):
            raise ValueError("Unrecorded failure")
        scores.update(dict.fromkeys(pred.ARMS, scores["raw"]))
        return {**result, "proof": {"rejection": d["status"]}, "regraded": 0}
    lookup = {}
    for run, archive in ((neutral, prior), (typed, history)):
        for k, key in identify(run["rules"], run["solutions"]).items():
            score = archive["scores"][k]
            if key in lookup and lookup[key][1] != score:
                raise ValueError("Identical execution with unequal grade")
            lookup[key] = (k, score)
    keys = identify(new["rules"], new["solutions"])
    if set(keys) != set(pred.ARMS):
        raise ValueError("Missing arm")
    proof = {}
    novel = len(set(keys.values()) - set(lookup))
    if novel != result["computed"]:
        raise ValueError("Unexpected re-evaluation")
    if novel:
        pair = base.reference(ref)
        truth = base.expected(*pair)
        original, tr, p = base.grade(d, *pair, None)
        if base.compact(tr) != base.compact(prior["proof"]["initial"]):
            raise ValueError("Different initial trace")
        trace = base.as_trace(tr)
        ctx = base.mapping_of(p, ref, trace)
        issues = base.failures(p)
        obj = d["geometry"]
        exact = top["results"]["joint"]["exact"]
    for arm, key in keys.items():
        if key in lookup:
            owner, z = lookup[key]
            proof[arm] = {"reused": owner}
        else:
            codes = new["rules"][arm]
            geo, q, proof[arm] = base.geometry(
                p, ctx, trace, original, issues, new["solutions"][arm], exact
            )
            z = base.program(
                q, geo, base.expand(obj, codes), truth, obj["stitches"], trace, exact
            )
            lookup[key] = (arm, z)
        scores[arm] = z
        if (
            z["peak_um"] > 10000
            or z["joint"] != z["verified"] * z["self_pass"] * z["full_rule"]
        ):
            raise ValueError("Invalid projection result")
    return {**result, "proof": proof, "regraded": novel}


def decision(t, pairs):
    a, b = t["all", "height"], t["all", "mode"]
    (joint,) = [
        r
        for r in pairs
        if r["group"] == "all" and r["control"] == "mode" and r["metric"] == "joint"
    ]
    flags = {
        "joint": int(min(joint["lo"], joint["graph_lo"]) > 0),
        "controls": int(a["joint"] > max(t["all", k]["joint"] for k in pred.ARMS[1:])),
        "verified": int(a["verified"] >= b["verified"]),
        "cut": int(a["t1_fail"] <= b["t1_fail"]),
        "fidelity": int(
            all(a[m] >= b[m] - 2000 * a["n"] for m in ("iou_sum", "f1_sum"))
        ),
    }
    return {**flags, "replace": int(all(flags.values()))}


def tables(rows):
    totals = {}
    pairs = []
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Population drift")
        for a in ARMS:
            t = [r["scores"][a] for r in seq]
            sums = {k: sum(v[k] for v in t) for k in t[0]}
            sums.update(
                iou_sum=sums["iou_ppm"],
                f1_sum=sums["f1_ppm"],
                peak_um=max(z["peak_um"] for z in t),
            )
            for k in ("iou_ppm", "f1_ppm", "cd_um"):
                sums[k] = round(sums[k] / n)
            totals[g, a] = {"group": g, "arm": a, "n": n, **sums}
            if a == "height":
                continue
            delta = np.array(
                [
                    [r["scores"]["height"][m] - r["scores"][a][m] for m in base.METRICS]
                    for r in seq
                ],
                dtype=float,
            )
            for j, k in enumerate(base.METRICS):
                if k.endswith("_ppm"):
                    delta[:, j] /= 1e6
            stats = base.cluster([r["group"] for r in seq], delta)
            for m, d, (mu, lo, hi), q in zip(
                base.METRICS, delta.T, base.interval(delta), stats, strict=True
            ):
                if q["delta_ppm"] != mu:
                    raise ValueError("Estimators disagree")
                pairs.append(
                    {
                        "group": g,
                        "control": a,
                        "metric": m,
                        "higher": int(sum(d > 0)),
                        "lower": int(sum(d < 0)),
                        "delta": int(mu),
                        "lo": int(lo),
                        "hi": int(hi),
                        "groups": q["groups"],
                        "graph_lo": q["lo_ppm"],
                        "graph_hi": q["hi_ppm"],
                    }
                )
    return {
        "execution_height_scores.csv": list(totals.values()),
        "execution_height_pairs.csv": pairs,
        "execution_height_gate.csv": [decision(totals, pairs)],
        "execution_height_reuse.csv": [
            {
                "images": len(rows),
                "changed": sum(int(r["computed"] > 0) for r in rows),
                "solves": sum(r["computed"] for r in rows),
                "graded": sum(r["regraded"] for r in rows),
            }
        ],
    }


def run(root, paired, refs, archive, published):
    old.private(root)
    info = read(root / pred.STUDY / "protocol.json")
    control = read(root / "neutral_grade/protocol.json")
    if (
        info["paired"] != digest(paired / "paired.json")
        or info["paired"] != control["paired"]
        or control["refs"] != digest(refs)
        or info["code"] != digest(Path(pred.__file__))
        or info["spec"] != digest(pred.SPEC)
        or any(info["archives"][k] != h for k, h in pred.CONTROLS.items())
    ):
        raise ValueError("Different study")
    sources = {
        pred.STUDY: archive,
        **{k: pred.CONTROLS[k] for k in ("typed_transfer", "neutral_joint", "draw")},
        **EXTRA,
    }
    arc = {k: old.bind(root / k, h) for k, h in sources.items()}
    tag = {
        "code": digest(Path(__file__)),
        "spec": info["spec"],
        "archives": sources,
        "refs": control["refs"],
        "paired": info["paired"],
        "helpers": base.signature(
            (
                "verify_typed_transfer",
                "grade_neutral_joint",
                "cluster_plan_rules",
                "score_stitch_vertex",
                "score_rule_recovery",
                "run_free_boundary",
                "solve_local_seam_graph",
                "summarize_visual_mates",
                "guard_cut_geometry",
            )
        ),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", tag)
    if read(out / "protocol.json") != tag:
        raise ValueError("Protocol mismatch")
    h = digest(out / "protocol.json")
    rows = []
    for i, ref in enumerate(old.cohort(paired, refs), 1):
        name = f"case_{i:03d}.json"
        sig = {k: idx[name] for k, idx in arc.items()}
        p = out / name
        if i > 8 and not published and p.exists():
            row = read(p)
            if row.pop("source") != h or row["rank"] != i or row["input"] != sig:
                raise ValueError("Different restart")
        else:
            items = [old.checked(root / k, v, i) for k, v in arc.items()]
            row = {"rank": i, "input": sig, **grade(items, sig, ref)}
            if not published and not p.exists():
                tmp = p.with_suffix(".pending")
                try:
                    record_json(tmp, json.loads(base.compact({"source": h, **row})))
                    tmp.replace(p)
                finally:
                    tmp.unlink(missing_ok=True)
        rows.append(row)
        if i == 8:
            pred.spatial.archive.save(out, "first", rows, published)
        if i % 25 == 0:
            print(i, flush=True)
    pred.spatial.archive.save(out, "all", rows, published, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
