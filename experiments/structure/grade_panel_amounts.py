"""Grade anonymous panel-level amounts against independent directed requests."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiments.structure import gather_parameter_bound as origin
from experiments.structure import grade_amount_interval as paired_effects
from experiments.structure import grade_neural_gather_count as base
from experiments.structure import predict_panel_amounts as pred

old = pred.old
model = pred.model
sep = base.sep
STUDY = "grade_panel_amounts"
CONTROL = "e14fdf2eb2d98e74c1698569a0d6ea4fccf83fc9819f8efca28dd66c8b82fdc8"
ARMS = pred.ARMS
FIELDS = ("count", "sites", "sides", "amounts")


def diagnose(target, index, commands):
    grouped = defaultdict(list)
    count = Counter(index)
    errors = {k: [] for k in ARMS}
    for i, (j, d, r, y) in zip(index, target, strict=True):
        grouped[i].append(origin.interval(r, y))
        for k in ARMS:
            side = commands[k][j]
            if not side or side[1] != d:
                raise ValueError("Direction drift")
            errors[k].append([int(count[i] > 1), abs(side[2] - r) * y / r])
    feasible = all(
        max(a for a, _ in intervals) <= min(b for _, b in intervals)
        for intervals in grouped.values()
    )
    return int(feasible), errors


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
    scores = learned["bins"]
    if (
        pred.decisions(proposal["decisions"]["original"], scores)
        != learned["decisions"]
    ):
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
    roles = [v[1] + 1 if v else 0 for v in item["rules"]]
    idx = pred.fit.groups(item["drawing"]["geometry"]["stitches"], roles).tolist()
    if idx != learned["groups"]:
        raise ValueError("Different panel addresses")
    target = (
        origin.cross.target(item["drawing"]["geometry"], mapping, truth)
        if mapping
        else None
    )
    if target != exchanged["target"]:
        raise ValueError("Reference drift")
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
        if s != origin.cross.recover(target, v):
            raise ValueError("Independent grade drift")
        if k in ("panel", "post"):
            values = [t[2] for t in v if t]
            if len(set(zip(idx, values, strict=True))) != len(set(idx)):
                raise ValueError("Different amounts within panel")
        result[k] = s
    ok, errors = (
        diagnose(target, idx, learned["decisions"])
        if result["original"]["sides"]
        else (0, {})
    )
    if result["panel"]["amounts"] > ok or result["post"]["amounts"] > ok:
        raise ValueError("Shared ratio bound violated")
    counts = Counter(idx)
    return {
        **record,
        "feasible": ok,
        "errors": errors,
        "requests": len(idx),
        "shared": sum(v for v in counts.values() if v > 1),
        "groups": len(counts),
        "scores": result,
        "key": exchanged["sources"][0],
        "repeat": int(len(exchanged["sources"]) > 1),
        "singleton": int(len(exchanged["sources"]) == 1),
    }


def gate(totals):
    a = totals["all"]
    s = totals["separated"]
    z = {
        "gain5": int(s["panel"]["amounts"] >= s["original"]["amounts"] + 5),
        "controls": int(
            all(s["panel"]["amounts"] > s[k]["amounts"] for k in ("edge", "post"))
        ),
        "full": int(a["panel"]["amounts"] >= a["original"]["amounts"]),
    }
    return {
        **z,
        "advance": int(all(z.values())),
        "resolve": int(10 * s["panel"]["feasible"] < 9 * s["panel"]["sides"]),
    }


def details(rows):
    chosen = [r for r in rows if r["separated"] and r["scores"]["original"]["sides"]]
    if len(chosen) != 70 or sum(r["requests"] for r in chosen) != 374:
        raise ValueError("Wrong conditional denominator")
    for k in ARMS:
        for subset, flag in (("all", None), ("single", 0), ("shared", 1)):
            values = [
                [v for shared, v in r["errors"][k] if flag is None or flag == shared]
                for r in chosen
            ]
            means = [sum(a) / len(a) for a in values if a]
            yield {
                "arm": k,
                "subset": subset,
                "designs": len(means),
                "requests": sum(map(len, values)),
                "hits": sum(v <= 3 for a in values for v in a),
                "mean_um": round(1000 * sum(means) / len(means)) if means else -1,
            }


def tables(rows):
    totals = {}
    results = []
    effects = []
    pairs = [
        (a, b, f) for j, a in enumerate(ARMS) for b in ARMS[:j] for f in ("amounts",)
    ]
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
            z.update(
                {
                    f: sum(r[f] for r in seq)
                    for f in ("feasible", "requests", "shared", "groups")
                }
            )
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
    return {
        "panel_amount_scores.csv": results,
        "panel_amount_pairs.csv": effects,
        "panel_amount_errors.csv": list(details(rows)),
        "panel_amount_gate.csv": [gate(totals)],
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
            for m in (
                pred,
                sep,
                model,
                old,
                base,
                paired_effects.prior,
                origin,
                origin.cross,
                pred.fit,
            )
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
