"""Grade availability separate from choosing an alternative on the image alone."""

import argparse
import json
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import forced_panel_groups as pred
from experiments.structure import grade_repeated_presence as previous

base = previous.base
STUDY = "forced_panel_groups_grade"
GRADE = "4786470efee23d2f849581aa5167d5ceaebc7859173516611907e21f3985a49c"
METRICS = (
    "valid",
    "roster",
    "panels",
    "stitches",
    "both",
    "incidence",
    "oriented",
    "exact",
    "complete",
    "named",
    "exact_named",
)


def grade(v, target, expected, required, initial):
    s = base.grade(v, target, expected)
    given = set(v.get("slots", []))
    return {
        **s,
        "roster": int(given == required),
        "exact_named": s["exact"] * s["named"],
        "still_missing": len(required - given),
        "extras": len(given - required),
        "displaced": len((initial & required) - given) if s["valid"] else 0,
        "added_true": len((given & required) - initial),
        "added_false": len(given - (initial | required)),
        "panel_delta": len(given) - len(required),
        "stitch_delta": s["pred"] - s["target"],
    }


def assess(items, sig, ref, cfg):
    draw, baseline, cached, history = items
    raw = pred.pred.base.STUDY
    first = pred.pred.STUDY
    if any(x["input"][raw] != sig[raw] for x in (draw, cached, history)) or any(
        x["input"][first] != sig[first] for x in (draw, history)
    ):
        raise ValueError("Forecast pairing")
    v = baseline["plans"]["height"]
    order = pred.ranking.rank(
        cfg["groups"], cfg["keys"], v["picks"], cached["odds"], True
    )
    if (
        draw["eligible"] != len(order)
        or [c["group"] for c in draw["choices"]] != order[:3]
    ):
        raise ValueError("Changed order")
    target = base.old.structure(json.loads(ref["geometry_text"]))
    expected = base.expected(*base.reference(ref))
    required = set(target[0])
    initial = set(v["slots"])
    control = grade(v, target, expected, required, initial)
    h = history["scores"]["height"]
    if (
        h["ref_split"]
        or any(control[m] != h[m] for m in h.keys() & control.keys())
        or control["still_missing"] != h["missing_panels"]
    ):
        raise ValueError("Reference mismatch")
    events = {g for g, _, _ in history["events"]["height"]}
    results = []
    for i in range(3):
        item = (
            draw["choices"][i]
            if i < len(draw["choices"])
            else {"plan": {"failure": "missing"}, "group": -1}
        )
        g = item["group"]
        p = item["plan"]
        r = grade(p, target, expected, required, initial)
        if g >= 0:
            keys = cfg["keys"]
            members = {keys[j][0] for j in cfg["groups"][g] if len(keys[j]) == 1}
            if (
                members & initial
                or (r["valid"] and not members <= set(p["slots"]))
                or (members <= required) != (g in events)
            ):
                raise ValueError("Wrong intervention")
        results.append({**r, "hit": int(g in events), "failure": p.get("failure", "")})
    return {
        **{k: history[k] for k in ("novel", "unseen", "missing", "group")},
        "height": control,
        "choices": results,
        "eligible": len(order),
    }


def status(c):
    if not c["valid"]:
        return "failed"
    if not c["panels"]:
        return "panel_under" if c["panel_delta"] < 0 else "panel_over"
    if not c["stitches"]:
        return "stitch_under" if c["stitch_delta"] < 0 else "stitch_over"
    if not c["incidence"]:
        return "connection"
    if not c["oriented"]:
        return "order"
    return "signed"


def prefix(row, k):
    plans = [row["height"], *row["choices"][:k]]
    return {m: max(v[m] for v in plans) for m in METRICS}


def tables(rows):
    scores = []
    effects = []
    causes = []
    for group, n in (("all", 500), ("unseen", 111), ("novel", 42), ("missing", 26)):
        sub = [r for r in rows if group == "all" or r[group]]
        if len(sub) != n:
            raise ValueError("Population")
        for k in range(4):
            z = [prefix(r, k) for r in sub]
            scores.append(
                {
                    "group": group,
                    "method": "height" if k == 0 else "union" + str(k),
                    "n": n,
                    **{m: sum(v[m] for v in z) for m in METRICS},
                }
            )
        for j in range(3):
            pairs = [(r["height"], r["choices"][j]) for r in sub]
            name = "rank" + str(j + 1)
            scores.append(
                {
                    "group": group,
                    "method": name,
                    "n": n,
                    **{m: sum(v[m] for _, v in pairs) for m in METRICS},
                }
            )
            for m in METRICS:
                effects.append(
                    {
                        "group": group,
                        "method": name,
                        "metric": m,
                        "gain": sum(v[m] > b[m] for b, v in pairs),
                        "loss": sum(v[m] < b[m] for b, v in pairs),
                    }
                )
        for label in ("true", "other"):
            for j in (0, 1, 2, 3):
                pairs = [
                    (r["height"], v)
                    for r in sub
                    for i, v in enumerate(r["choices"], 1)
                    if (not j or i == j) and v["hit"] == int(label == "true")
                ]
                causes.append(
                    {
                        "group": group,
                        "rank": j,
                        "suggestion": label,
                        "attempts": len(pairs),
                        **{
                            k: sum(status(v) == k for _, v in pairs)
                            for k in (
                                "failed",
                                "panel_under",
                                "panel_over",
                                "stitch_under",
                                "stitch_over",
                                "connection",
                                "order",
                                "signed",
                            )
                        },
                        "base_graph": sum(b["incidence"] for b, v in pairs),
                        "graph_gain": sum(
                            v["incidence"] > b["incidence"] for b, v in pairs
                        ),
                        "signed_gain": sum(
                            v["oriented"] > b["oriented"] for b, v in pairs
                        ),
                        "moved": sum(v["displaced"] > 0 for _, v in pairs),
                        "displaced": sum(v["displaced"] for _, v in pairs),
                        "still_missing": sum(
                            v["valid"] and v["still_missing"] > 0 for _, v in pairs
                        ),
                        "exact_set": sum(v["roster"] for _, v in pairs),
                        "added_true": sum(v["added_true"] for _, v in pairs),
                        "added_false": sum(v["added_false"] for _, v in pairs),
                    }
                )
    z = {x["method"]: x for x in scores if x["group"] == "novel"}
    gate = {m: z["union3"][m] - z["height"][m] for m in ("incidence", "oriented")}
    gate["advance"] = int(gate["incidence"] >= 3 and gate["oriented"] >= 2)
    return {
        "forced_panel_" + k + ".csv": v
        for k, v in (
            ("scores", scores),
            ("effects", effects),
            ("causes", causes),
            ("gate", [gate]),
        )
    }


def run(root, paired, refs, receipt, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    path = root / pred.pred.STUDY / "protocol.json"
    prev = read(root / previous.STUDY / "protocol.json")
    if not (
        cfg["spec"] == digest(pred.SPEC)
        and cfg["code"] == digest(Path(pred.__file__))
        and cfg["paired"] == prev["paired"] == digest(paired / "paired.json")
        and cfg["base"] == digest(path)
        and prev["refs"] == digest(refs)
        and prev["code"] == digest(Path(previous.__file__))
        and prev["archives"][pred.pred.STUDY] == pred.DRAW
    ):
        raise ValueError("Different archives")
    spec = read(path)
    cohort = base.old.cohort(paired, refs)
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "archives": {
            pred.STUDY: receipt,
            pred.pred.base.STUDY: pred.pred.CONTROL,
            pred.pred.STUDY: pred.DRAW,
            previous.STUDY: GRADE,
        },
        "paired": cfg["paired"],
        "refs": digest(refs),
        "modules": [
            digest(Path(m.__file__)) for m in (base, pred, pred.store, pred.ranking)
        ],
        "helpers": signature(
            (
                "grade_typed_links",
                "grade_conditional_links",
                "stitch_topology",
                "score_coupled_images",
                "score_rule_recovery",
                "score_stitch_program",
            )
        ),
    }

    def process(i, items, sig):
        return assess(items, sig, cohort[i - 1], spec)

    if full:
        pred.store.old.base.check(root / STUDY, "first")
    pred.store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        cli.add_argument(k, type=Path)
    cli.add_argument("receipt")
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
