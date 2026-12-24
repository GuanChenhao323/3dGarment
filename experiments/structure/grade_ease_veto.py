"""Grade frozen vetoes independently and audit the original disputed addresses."""

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_joint_ease import evaluate
from compare_visible_repairs import pair
from minimum_seam_radius import individual
from ordered_maps import alternatives
from score_rule_recovery import expected, score
from score_stitch_program import parse_output, reference
from seam_reach import floor_error
from witness_obstructions import minimum_counts

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_ease_veto as src
from experiments.structure import draw_novel_counts as model
from experiments.structure import predict_ease_veto as pred
from sewable.gen.stitch_program import compact, expand

SPEC = pred.SPEC
STUDY = "grade_ease_veto"
ARCHIVES = {
    src.STUDY: "1894c9e7790dc7eb4b6b687e52545c47bd5a18b2de3fd0998f0fa725820418dd",
    pred.STUDY: src.ARCHIVES[pred.STUDY],
    "draw": pred.ARCHIVES["draw"],
    "typed_construction_grade": model.BASE,
    "audit_ease": model.match.ARCHIVES["audit_ease"],
    "audit_vector_intervals": "7017d698727638eca5d1333000f051380f5c8591ca08874c1febdb8897faad3c",
    "audit_vector_correspondence": model.match.ARCHIVES["audit_vector_correspondence"],
}
KEEP = (
    "valid",
    "solver_failed",
    "relation_rejected",
    "complete",
    "matched",
    "over",
    "fixed",
    "harmed",
    "t1_fail",
    "t2",
    "verified",
    "iou_ppm",
    "f1_ppm",
)
FIELDS = ("full_rule", "self_pass", "joint", "plain_hits", "ease_hits", "gather_hits")
ROLES = ("unmatched", "seam_equal", "ease", "gather", "nonmodal")
BOUNDS = ("new_low", "new_high", "rescued_low", "rescued_high")
TAGS = ("all", "unseen", "novel", "changed")


def changes(data, target, truth):
    graphs = [old.structure(v) for v in data]
    if graphs[0] != graphs[1]:
        raise ValueError("Changed input links")
    blocks = alternatives(graphs[0], target)
    lens = []
    for obj in data:
        p = parse_output(compact(obj), "geometry")[0]
        lens.append(
            {
                u: individual(p.edge(u), 10.0)[0]
                for a, b, _ in graphs[0][1]
                for u in (a, b)
            }
        )

    def count(m):
        new = rescued = 0
        for a, b, _ in graphs[0][1]:
            if a not in m:
                continue
            k, donor, value, _ = truth[pair(m[a], m[b])]
            if m[b] == donor:
                a, b = b, a
            if m[a] != donor:
                raise ValueError("Invalid direction")
            x, y = [
                int(floor_error([k, a, b, value], r[a], r[b]) > 3.000001) for r in lens
            ]
            new += y * (1 - x)
            rescued += x * (1 - y)
        n = len(m) // 2
        return [new, n - new, rescued, n - rescued]

    a, b, c, d = minimum_counts(blocks, count)
    return dict(zip(BOUNDS, [a, len(truth) - b, c, len(truth) - d], strict=True))


def label(trace, truth):
    if trace["source"] == "unmatched":
        return "unmatched"
    kind, _, v, _ = truth[pair(*trace["gt"])]
    if trace["source"] != "gt_match" or trace["type"] != kind:
        raise ValueError("Bad reference link")
    return "nonmodal" if kind == "gather" and abs(v - 1.1) > 1e-6 else kind


def inventory(dec, trace, truth):
    labels = {}
    counts = Counter()
    for j, (a, b, t) in enumerate(
        zip(dec["base"], dec["interval"], trace, strict=True)
    ):
        if not a:
            continue
        role = label(t, truth)
        labels[j] = role
        counts[(role, b[0] if b else "seam_equal")] += 1
    return labels, {k: {m: counts[k, m] for m in ROLES[1:4]} for k in ROLES}


def metrics(z, attached, signed, nonmodal):
    if (
        z["verified"] != attached["verified"]
        or z["complete"] != attached["complete"]
        or signed > z["verified"]
    ):
        raise ValueError("Control outcome changed")
    return {
        **{k: z[k] for k in KEEP},
        **{"bare_" + k: z[k] for k in FIELDS},
        **{k: attached[k] for k in FIELDS},
        "signed_verified": signed,
        "signed_joint": signed * attached["joint"],
        "nonmodal_hits": nonmodal,
    }


def nonmodal(obj, rules, truth, trace):
    return score(truth, obj["stitches"], expand(obj, rules), trace)["other_gather"][
        "three"
    ]


def grade(items, sig, ref, pilot):
    raw, dec, draw, control, attach, signed, v = items
    if (
        raw["input"][0] != sig[1]
        or raw["input"][2] != sig[2]
        or dec["input"][1] != sig[2]
        or raw["owners"] != src.groups(dec)
    ):
        raise ValueError("Unpaired records")
    base = draw["drawings"][draw["owners"]["joint"]]["entries"]["separate"]
    obj = base["drawing"]["geometry"]
    if dec["base"] != base["rules"]:
        raise ValueError("Wrong rule base")
    gt = reference(ref)
    truth = expected(*gt)
    target = old.structure(json.loads(ref["geometry_text"]))
    top = v["levels"]
    z = control["scores"]["separate"]
    initial = control["proof"]["separate"]["initial"]["correspondence"]
    labels, confusion = inventory(dec, initial, truth)
    ev = signed["scores"]["original"]
    stem = metrics(
        z,
        attach["scores"]["interval"],
        ev["signed_verified"],
        nonmodal(obj, dec["base"], truth, initial),
    )
    if any(
        stem[k] != ev[k]
        for k in ("complete", "verified", "joint", "signed_verified", "signed_joint")
    ):
        raise ValueError("Wrong baseline")
    results = {}
    proofs = {}
    for k in pred.ARMS:
        owner = raw["owners"][k]
        if k != owner:
            if dec["remove"][k] != dec["remove"][owner]:
                raise ValueError("Bad reuse")
            results[k] = results[owner]
            continue
        entry = base if k == "keep" else raw["entries"][k]
        rules, attached = pred.commands(dec, k)
        if rules != entry["rules"]:
            raise ValueError("Wrong solve")
        scored = stem.copy()
        bounds = dict.fromkeys(BOUNDS, 0)
        if k != "keep" or pilot:
            result = model.grade(entry, top, ref, target, gt)
            a = result["scores"]
            proofs[k] = result["proof"]
            if not a["valid"]:
                scored = dict.fromkeys(stem, 0)
                for name in KEEP:
                    scored[name] = a[name]
                scored["valid"] = 0
            else:
                item = entry["drawing"]["geometry"]
                trace = proofs[k]["initial"]["correspondence"]
                p = parse_output(compact(item), "geometry")[0]
                q = model.match.restore(p, **entry["solution"]["step"])
                bare = evaluate(truth, item, trace, a, q, rules)
                if any(bare[f] != a[f] for f in ("full_rule", "self_pass", "joint")):
                    raise ValueError("Changed Separate check")
                extra = evaluate(truth, item, trace, a, q, attached)
                scored = metrics(
                    {**a, **bare},
                    extra,
                    a["signed_verified"],
                    nonmodal(item, rules, truth, trace),
                )
                if top["oriented"] and k != "keep":
                    bounds = changes([obj, item], target, truth)
            if k == "keep" and scored != stem:
                raise ValueError("Original scoring mismatch")
        removed = Counter(labels[j] for j in dec["remove"][k])
        results[k] = {**scored, **bounds, **{"removed_" + m: removed[m] for m in ROLES}}
    return {
        "unseen": v["unseen"],
        "novel": v["novel"],
        "eligible": top["oriented"],
        "changed": int(bool(dec["remove"]["ease"])),
        "inventory": confusion,
        "scores": results,
        "proof": proofs,
    }


def decision(s):
    a, b = s["ease"], s["keep"]
    return int(
        all(
            a[k] > b[k] and a[k] >= max(s[j][k] for j in ("random", "weak"))
            for k in ("signed_verified", "signed_joint")
        )
        and a["t1_fail"] <= b["t1_fail"]
        and a["nonmodal_hits"] >= b["nonmodal_hits"]
        and all(a[k] >= b[k] - 500000 for k in ("iou_ppm", "f1_ppm"))
    )


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Missing ranks")
    scores = []
    pairs = []
    confusion = []
    for tag in TAGS:
        sub = [r for r in rows if tag == "all" or r[tag]]
        agg = {}
        for k in pred.ARMS:
            z = [r["scores"][k] for r in sub]
            agg[k] = {f: sum(x[f] for x in z) for f in z[0]}
            scores.append(
                {
                    "group": tag,
                    "arm": k,
                    "n": len(sub),
                    "eligible": sum(r["eligible"] for r in sub),
                    **agg[k],
                }
            )
        for a, b in (
            ("ease", "keep"),
            ("weak", "keep"),
            ("random", "keep"),
            ("ease", "weak"),
            ("ease", "random"),
        ):
            for f in (
                "complete",
                "t2",
                "t1_fail",
                "verified",
                "signed_verified",
                "joint",
                "signed_joint",
                "bare_joint",
            ):
                delta = [r["scores"][a][f] - r["scores"][b][f] for r in sub]
                pairs.append(
                    {
                        "group": tag,
                        "arm": a,
                        "vs": b,
                        "metric": f,
                        "win": delta.count(1),
                        "loss": delta.count(-1),
                        "tie": delta.count(0),
                    }
                )
        for k in ROLES:
            confusion.append(
                {
                    "group": tag,
                    "reference": k,
                    **{j: sum(r["inventory"][k][j] for r in sub) for j in ROLES[1:4]},
                }
            )
        if tag == "all":
            gate = [{"n": len(sub), "advance": decision(agg)}]
    return {
        "ease_veto_scores.csv": scores,
        "ease_veto_pairs.csv": pairs,
        "ease_veto_roles.csv": confusion,
        "ease_veto_gate.csv": gate,
    }


def run(root, paired, refs, published):
    old.private(root)
    truth = old.cohort(paired, refs)
    archives = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "refs": old.digest(refs),
        "paired": old.digest(paired / "paired.json"),
        "helpers": model.signature(
            (
                "audit_joint_ease",
                "score_rule_recovery",
                "grade_redraw",
                "ordered_maps",
                "minimum_seam_radius",
                "seam_reach",
                "witness_obstructions",
            )
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Stale protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            items = [old.checked(p, f, i) for p, f in archives]
            sig = [f[f"case_{i:03d}.json"] for _, f in archives]
            z = grade(items, sig, truth[i - 1], i <= 8)
            rows.append({"rank": i, "input": sig, **z})
            if i % 100 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
