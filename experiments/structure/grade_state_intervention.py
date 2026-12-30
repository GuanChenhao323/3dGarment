"""Independent grading after replay on S358's supplied graphs."""

import argparse
import json
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import grade_command_state as base
from experiments.structure import state_intervention as pred
from experiments.structure import supplied_instructions as history

store = pred.store
axis = base.axis
STUDY = "grade_state_intervention"
OLD = "55af12d0d73f920a3fe8e51e94804a5e492ea64a313a067fb8230ddd308ca6c5"


def evaluate(items, sig, ref, m, options):
    row, b, h, image = items
    k = pred.old.STUDY
    if (
        row["input"][k] != sig[k]
        or h["input"][k] != sig[k]
        or image["input"][pred.state.STUDY] != row["input"][pred.state.STUDY]
        or any(v["novel"] != b["novel"] for v in (row, h, image))
    ):
        raise ValueError("Case mismatch")
    if not row["novel"]:
        return {"novel": False}
    plan = b["plans"]["graph_joint"]
    prior = b["results"]["graph_joint"]
    truth = base.old.expected(*base.old.reference(ref))
    desired = base.prior.counts(t[0] for t in truth.values())
    gt = base.annotated(
        base.old.old.structure(json.loads(ref["geometry_text"])), truth=truth
    )
    target = {k: base.rings(gt, k == "sewn") for k in ("exact", "sewn")}
    structure = {"exact": prior["exact"], "sewn": prior["oriented"]}
    out = {}
    for arm in base.ARMS:
        c = row["outputs"][arm]
        stats = base.prior.judge(plan, c, target, desired, structure)
        ranks = (
            axis.solve(
                {**plan, "operations": c}, "operations", target["sewn"], options, m
            )
            if structure["sewn"]
            else [0, 0]
        )
        base.reach.cause(*ranks)
        if ranks[1] != h["results"]["graph_joint_mode"][1] or any(
            (ranks[0] >= j) != bool(stats[v])
            for j, v in ((2, "kind"), (3, "donor"), (7, "full"))
        ):
            raise ValueError("Feasibility drift")
        if arm in ("emitted", "mode"):
            field = "mode" if arm == "mode" else "operations"
            if c != plan[field] or list(ranks) != h["results"]["graph_joint_" + field]:
                raise ValueError("Changed baseline")
        out[arm] = {**stats, "scale": int(ranks[0] >= 6)}
    return {
        "novel": True,
        "external_new": h["external_new"],
        "fallback": row["fallback"],
        "scores": out,
        "original": image["scores"],
        "signed": prior["oriented"],
        "available": int(h["results"]["graph_joint_mode"][1] >= 3),
    }


def tables(rows):
    counts = []
    pairs = []
    for g, n in (("novel", 42), ("external_new", 14)):
        sub = [r for r in rows if r.get(g)]
        if len(sub) != n:
            raise ValueError("Cohort drift")
        for k in base.ARMS:
            z = {
                "group": g,
                "arm": k,
                "n": n,
                "fallback": sum(r["fallback"] for r in sub) if k == "aligned" else 0,
                "signed": sum(r["signed"] for r in sub),
                "available": sum(r["available"] for r in sub),
            }
            for f in base.METRICS:
                z[f] = sum(r["scores"][k][f] for r in sub)
                z["image_" + f] = sum(r["original"][k][f] for r in sub)
                for c in (
                    ["image", "aligned", "mode", "independent"]
                    if k == "shared"
                    else ["image"]
                ):
                    diff = [
                        r["scores"][k][f]
                        - (r["original"][k][f] if c == "image" else r["scores"][c][f])
                        for r in sub
                    ]
                    pairs.append(
                        {
                            "group": g,
                            "arm": k,
                            "control": c,
                            "metric": f,
                            "higher": diff.count(1),
                            "lower": diff.count(-1),
                        }
                    )
            counts.append(z)
    return {"state_intervention.csv": counts, "state_intervention_pairs.csv": pairs}


def run(root, paired, refs, data, receipt, scores, full, published):
    m = read(root / "regional_fit/all/done.json")
    meta = read(root / pred.STUDY / "protocol.json")
    previous = read(root / base.STUDY / "protocol.json")
    if (
        meta["code"] != digest(Path(pred.__file__))
        or meta["paired"] != digest(paired / "paired.json")
        or meta["paired"] != previous["paired"]
        or previous["refs"] != digest(refs)
        or meta["spec"] != digest(pred.SPEC)
        or previous["code"] != digest(Path(base.__file__))
    ):
        raise ValueError("Inputs changed")
    options = axis.inventory(m, axis.load_fit(root, data, {"paired": meta["paired"]}))
    tag = {
        "code": digest(Path(__file__)),
        "spec": meta["spec"],
        "refs": previous["refs"],
        "paired": meta["paired"],
        "archives": {
            pred.STUDY: receipt,
            pred.old.STUDY: pred.SOURCE,
            history.STUDY: OLD,
            base.STUDY: scores,
        },
        "helpers": previous["helpers"],
        "modules": [digest(Path(q.__file__)) for q in (pred, base, store, history)],
    }
    pop = store.old.cohort(paired, refs)
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1], m, options),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "data"):
        p.add_argument(k, type=Path)
    for k in ("receipt", "scores"):
        p.add_argument(k)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
