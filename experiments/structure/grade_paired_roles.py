"""Grade paired role corrections against fixed S209 geometry and S217 outcomes."""

import argparse
from pathlib import Path

import numpy as np

from experiments.structure import grade_amount_interval as paired_effects
from experiments.structure import grade_neural_gather_count as base
from experiments.structure import predict_paired_roles as pred

old = pred.old
model = pred.model
sep = base.sep
STUDY = "grade_paired_roles"
CONTROL = "e14fdf2eb2d98e74c1698569a0d6ea4fccf83fc9819f8efca28dd66c8b82fdc8"
ARMS = ("original", *pred.fit.ARMS)
FIELDS = ("count", "sites", "sides", "amounts")


def evaluate(items, sig, ref):
    orig, raw, loc, proposal, learned, exchanged = items
    if (
        orig["input"][:2] != sig[1:3]
        or orig["input"][-1] != sig[3]
        or learned["input"] != sig[3]
        or exchanged["input"][1:4] != [sig[3], sig[1], sig[2]]
        or exchanged["input"][-1] != sig[0]
    ):
        raise ValueError("Pairing drift")
    scores = learned["scores"]
    if pred.decisions(proposal, scores) != learned["decisions"]:
        raise ValueError("Changed roles")
    item = raw["drawings"][raw["owners"]["joint"]]["entries"]["separate"]
    if item["rules"] != learned["decisions"]["original"]:
        raise ValueError("Changed original")
    record = {k: orig[k] for k in ("order", "separated", "novel", "unseen")}
    truth = sep.base.expected(*sep.base.reference(ref))
    count = sum(k == "gather" for k, *_ in truth.values())
    mapping = (
        {tuple(a): tuple(b) for a, b in loc["addresses"]} if record["order"] else {}
    )
    result = {}
    for k in ARMS:
        v = learned["decisions"][k]
        s = (
            sep.recovery(item["drawing"]["geometry"], v, mapping, truth)
            if mapping
            else dict.fromkeys(FIELDS, 0)
        )
        s["count"] = int(record["order"] and count == sum(bool(t) for t in v))
        if k == "original" and any(s[f] != orig["scores"][k][f] for f in FIELDS):
            raise ValueError("Original drift")
        if (
            not 0
            <= s["amounts"]
            <= s["sides"]
            <= s["sites"]
            <= s["count"]
            <= record["order"]
        ):
            raise ValueError("Bad grades")
        result[k] = s
    return {
        **record,
        "scores": result,
        "key": exchanged["sources"][0],
        "repeat": int(len(exchanged["sources"]) > 1),
        "singleton": int(len(exchanged["sources"]) == 1),
    }


def gate(totals, lower):
    a = totals["all"]
    s = totals["separated"]
    z = {
        "gain5": int(a["paired"]["sides"] >= a["original"]["sides"] + 5),
        "controls": int(
            all(a["paired"]["sides"] > a[k]["sides"] for k in ("ce", "independent"))
        ),
        "positive": int(lower > 0),
        "amounts": int(all(a["paired"]["amounts"] >= a[k]["amounts"] for k in ARMS)),
        "separated": int(
            all(s["paired"][k] >= s["original"][k] for k in ("sides", "amounts"))
        ),
    }
    return {**z, "advance": int(all(z.values()))}


def tables(rows):
    totals = {}
    results = []
    effects = []
    pairs = [(a, b, f) for j, a in enumerate(ARMS) for b in ARMS[:j] for f in FIELDS]
    for g, n in (
        ("all", 500),
        ("repeat", 259),
        ("singleton", 241),
        ("separated", 296),
        ("unseen", 111),
        ("novel", 42),
    ):
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Population")
        totals[g] = {}
        for k in ARMS:
            z = {"group": g, "arm": k, "n": n, "order": sum(r["order"] for r in seq)}
            z.update({f: sum(r["scores"][k][f] for r in seq) for f in FIELDS})
            totals[g][k] = z
            results.append(z)
        delta = np.array(
            [[r["scores"][a][f] - r["scores"][b][f] for a, b, f in pairs] for r in seq]
        )
        clusters = paired_effects.prior.cluster([r["key"] for r in seq], delta.tolist())
        for (a, b, f), d, (mean, lo, hi), t in zip(
            pairs, delta.T, paired_effects.prior.interval(delta), clusters, strict=True
        ):
            if mean != t["delta_ppm"]:
                raise ValueError("Mean drift")
            effects.append(
                {
                    "group": g,
                    "arm": a,
                    "control": b,
                    "metric": f,
                    "n": n,
                    "gain": int(sum(d > 0)),
                    "loss": int(sum(d < 0)),
                    "delta_ppm": int(mean),
                    "lo": int(lo),
                    "hi": int(hi),
                    "plans": t["groups"],
                    "cluster_lo": t["lo_ppm"],
                    "cluster_hi": t["hi_ppm"],
                }
            )
    if (
        totals["all"]["original"]["sides"] != 212
        or totals["repeat"]["original"]["sides"] != 157
    ):
        raise ValueError("Exchange drift")
    (lower,) = [
        z["cluster_lo"]
        for z in effects
        if (z["group"], z["arm"], z["control"], z["metric"])
        == ("all", "paired", "independent", "sides")
    ]
    return {
        "paired_role_scores.csv": results,
        "paired_role_pairs.csv": effects,
        "paired_role_gate.csv": [gate(totals, lower)],
    }


def run(root, paired, refs, archive, published):
    old.private(root)
    tag = old.read(root / base.STUDY / "protocol.json")
    p = old.read(root / pred.STUDY / "protocol.json")
    if (
        tag["paired"] != old.digest(paired / "paired.json")
        or tag["refs"] != old.digest(refs)
        or p["paired"] != tag["paired"]
        or p["code"] != old.digest(Path(pred.__file__))
        or p["spec"] != old.digest(pred.fit.SPEC)
        or p["archive"] != tag["archives"][base.pred.STUDY]
    ):
        raise ValueError("Wrong source")
    sources = {
        base.STUDY: CONTROL,
        **{
            k: tag["archives"][k]
            for k in ("draw", base.mag.prior.STUDY, base.pred.STUDY)
        },
        pred.STUDY: archive,
        "plan_matched_exchange_checked": "0fbb8bb76dcd8ff0dbaa7d21a038b1bb469cb32b739b7d304ac53a2d093ee927",
    }
    arc = [(root / k, old.bind(root / k, h)) for k, h in sources.items()]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": p["spec"],
        "archives": sources,
        "paired": p["paired"],
        "refs": tag["refs"],
        "modules": [
            old.digest(Path(m.__file__))
            for m in (pred, sep, model, old, base, paired_effects.prior)
        ],
        "helpers": model.signature(
            (
                "score_rule_recovery",
                "score_stitch_program",
                "summarize_visual_mates",
                "cluster_plan_rules",
            )
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    cohort = old.cohort(paired, refs)
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            items = [old.checked(p, idx, i) for p, idx in arc]
            rows.append(
                {"rank": i, "input": sig, **evaluate(items, sig, cohort[i - 1])}
            )
            if i % 100 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("archive")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
