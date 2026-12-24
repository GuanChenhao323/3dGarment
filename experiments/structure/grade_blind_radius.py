"""Grade blind radius controls after prediction, retaining all 500 image designs."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from grade_stitch_vertex import as_trace
from run_free_boundary import mapping_of
from score_stitch_program import reference
from summarize_visual_mates import interval

from experiments.structure import audit_novel_counts as old
from experiments.structure import blind_radius as src
from experiments.structure import draw_novel_counts as model
from experiments.structure import grade_chord_frame as prior
from experiments.structure import radius_score as score

SPEC = src.SPEC
STUDY = "grade_blind_radius"
PARENTS = {
    **src.ARCHIVES,
    "neutral_grade": "fbeb24bae490f994e3ec6ab287d34b755c33c029a0e3d5bde28d6d72d31ecc01",
    "grade_soft_veto": prior.BASE["grade_soft_veto"],
    "audit_vector_correspondence": prior.BASE["audit_vector_correspondence"],
}
PAIRS = (
    ("early", "wide"),
    ("early", "late"),
    ("wide", "late"),
    ("late", "equal10"),
    ("wide", "equalwide"),
    ("equalwide", "equal10"),
)
BINARY = (*prior.BINARY, "full_rule", "self_pass")
MEANS = ("iou_ppm", "f1_ppm")
METRICS = (*BINARY, *MEANS)


def evaluate(items, sig, ref, pilot):
    blind, draw, n, dec, ctrl, base, v = items
    if (
        blind["input"] != sig[1:4]
        or ctrl["input"]["neutral_joint"] != sig[2]
        or ctrl["input"]["draw"] != sig[1]
        or base["input"][1:3] != [sig[3], sig[1]]
        or base["input"][6] != sig[6]
    ):
        raise ValueError("Mismatched archives")
    x = draw["drawings"][draw["owners"]["joint"]]
    d = x["free"]["drawing"]
    obj = d["geometry"]
    p = src.geometry(d)
    exact = v["levels"]["exact"]
    gt = reference(ref)
    trace = as_trace(ctrl["proof"]["initial"])
    if sorted(score.neutral.compare(p, trace["oracle"])) != trace["before"]:
        raise ValueError("Wrong initial geometry")
    raw = ctrl["scores"]["raw"]

    @lru_cache(maxsize=1)
    def initial():
        return model.match.assignments(p, gt[0])["original"]

    @lru_cache(maxsize=1)
    def context():
        return mapping_of(p, ref, trace)

    scores = {"early": {k: base["scores"]["keep"][k] for k in prior.FIELDS}}
    if blind["decl"] != prior.attach(dec["base"], dec["interval"]):
        raise ValueError("Changed attachment")
    if pilot:
        target = old.structure(json.loads(ref["geometry_text"]))
        original, _ = prior.assess(
            x["entries"]["separate"], blind["decl"], v["levels"], ref, target, gt
        )
        if scores["early"] != original:
            raise ValueError("Early replay drift")
    proof = {}
    for small, large, key in (
        ("late", "wide", "separate"),
        ("equal10", "equalwide", "equal"),
    ):
        rules = n["rules"][key]
        decl = blind["decl"] if small == "late" else rules
        sol = n["solutions"][key]
        z = ctrl["scores"][key]
        q = model.match.restore(p, **sol["step"])
        shift = score.check_motion(p, q, 10)
        if round(shift * 1000) != z["peak_um"]:
            raise ValueError("Wrong small projection")
        if pilot:
            z10, _ = score.geometry(p, q, trace, raw, context(), exact, 10)
            if any(z[k] != t for k, t in z10.items()):
                raise ValueError("Original geometry changed")
        scores[small] = score.attach(p, q, obj, decl, gt, trace, z, initial)
        if pilot:
            r, _ = prior.assess(
                {"drawing": d, "solution": sol, "rules": rules},
                decl,
                v["levels"],
                ref,
                target,
                gt,
            )
            if r != scores[small]:
                raise ValueError("10 mm grade changed")
        new = blind["solutions"][large]
        if new == sol:
            proof[large] = {"owner": small}
            scores[large] = scores[small]
        elif new["status"] != "ok":
            proof[large] = {"error": new["status"]}
            scores[large] = score.failed(new)
        else:
            w = model.match.restore(p, **new["step"])
            now, proof[large] = score.geometry(
                p, w, trace, raw, context(), exact, blind["radius"]
            )
            scores[large] = score.attach(p, w, obj, decl, gt, trace, now, initial)
        if scores[large]["valid"] and any(
            scores[large][f] != scores[small][f]
            for f in ("matched", "complete", "full_rule")
        ):
            raise ValueError("Same input received different correspondence")
    if any(scores[k]["valid"] != blind["scores"][k]["valid"] for k in src.ARMS):
        raise ValueError("Lost a failure")
    return {
        "scores": scores,
        "proof": proof,
        "unseen": v["unseen"],
        "novel": v["novel"],
    }


def contrast(sub, a, b, head):
    d = np.array([[r[a][k] - r[b][k] for k in METRICS] for r in sub], float)
    d[:, len(BINARY) :] /= 1e6
    out = []
    for j, (k, (m, lo, hi)) in enumerate(zip(METRICS, interval(d), strict=True)):
        out.append(
            {
                **head,
                "a": a,
                "b": b,
                "metric": k,
                "higher": int((d[:, j] > 0).sum()),
                "lower": int((d[:, j] < 0).sum()),
                "diff_ppm": m,
                "lo": lo,
                "hi": hi,
            }
        )
    return out


def tables(rows):
    totals = []
    pairs = []
    gate = []
    for group, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        sub = [r["scores"] for r in rows if group == "all" or r[group]]
        if len(sub) != n:
            raise ValueError("Changed denominator")
        head = {"group": group, "n": n}
        sums = {}
        for k in src.ARMS:
            t = {f: sum(r[k][f] for r in sub) for f in prior.FIELDS}
            sums[k] = t
            totals.append(
                {**head, "arm": k, **t, **{f: round(t[f] / n) for f in MEANS}}
            )
        for a, b in PAIRS:
            c = contrast(sub, a, b, head)
            pairs.extend(c)
            if group == "all" and (a, b) == ("early", "wide"):
                lo = next(r["lo"] for r in c if r["metric"] == "signed_verified")
                checks = prior.gate(sums[b], sums[a], n)
                gate.append(
                    {
                        "a": a,
                        "b": b,
                        "lower_ppm": lo,
                        "counts_and_fidelity": checks,
                        "pass": int(checks and lo > 0),
                    }
                )
    return {
        "blind_radius_scores.csv": totals,
        "blind_radius_pairs.csv": pairs,
        "blind_radius_gate.csv": gate,
    }


def run(root, paired, refs, published):
    old.private(root)
    blind = root / src.STUDY
    archive = old.digest(blind / "all/done.json")
    receipt = old.read(blind / "protocol.json")
    if (
        receipt["code"] != old.digest(Path(src.__file__))
        or receipt["spec"] != old.digest(SPEC)
        or receipt["archives"] != src.ARCHIVES
    ):
        raise ValueError("Changed blind protocol")
    idx = old.bind(blind, archive)
    if sorted(k for k in idx if k.startswith("case_")) != [
        f"case_{i:03d}.json" for i in range(1, 501)
    ]:
        raise ValueError("Incomplete predictions")
    archives = {src.STUDY: archive, **PARENTS}
    cohort = old.cohort(paired, refs)
    arc = [(root / k, old.bind(root / k, h)) for k, h in archives.items()]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": archives,
        "paired": old.digest(paired / "paired.json"),
        "refs": old.digest(refs),
        "grader": old.digest(Path(prior.__file__)),
        "match": old.digest(Path(model.match.__file__)),
        "score": old.digest(Path(score.__file__)),
        "helpers": model.signature(
            (
                "grade_neutral_joint",
                "grade_redraw",
                "run_free_boundary",
                "audit_joint_ease",
                "score_rule_recovery",
                "summarize_visual_mates",
            )
        ),
        "source": old.digest(Path(src.__file__)),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Stale protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [f[f"case_{i:03d}.json"] for _, f in arc]
            items = [old.checked(path, f, i) for path, f in arc]
            z = evaluate(items, sig, cohort[i - 1], i <= 8)
            rows.append({"rank": i, "input": sig, **z})
            if i % 25 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
