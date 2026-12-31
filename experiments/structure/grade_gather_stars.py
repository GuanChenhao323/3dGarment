"""Score predicted stars and separate root-assisted and interval diagnostics."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import gather_relative_shift as last
from experiments.structure import gather_star_choice as pred
from sewable.gen.stitch_program import compact, expand

prev = last.prev
store = pred.store
STUDY = "grade_gather_stars"
ARCHIVES = {
    **last.ARCHIVES,
    last.STUDY: "fcd34fbec31204ee0a58d0eb307986bd2ab8e73adddd24f47ae9236e886f7a11",
    pred.STUDY: "6f1f37e66994789c1f7f3e562e12b860f8d0c48616367347227421914adc5511",
}
SUPPLIED = ("unchanged", "equal", "proportion", "learned")
METRICS = ("signed", "exact", "geometric")
LO, HI = map(float, (pred.fit.LO, pred.fit.HI))


def invert(a, b, l, h):
    if h < l:
        return math.inf, -math.inf
    u = (l - b) / a if l > LO else (-math.inf if a > 0 else math.inf)
    v = (h - b) / a if h < HI else (math.inf if a > 0 else -math.inf)
    return (u, v) if a > 0 else (v, u)


def bound(rows, groups, mode):
    for group in groups:
        lo, hi = LO, HI
        for node in [group, *group["children"]]:
            a, b = (
                (node.get("a", 1.0), node.get("b", 0.0))
                if mode == "learned"
                else (1.0, 0.0)
            )
            for i in node["ids"]:
                x = rows[i]
                l, h = last.interval(x["p"], x["r"], x["y"], "absolute")
                u, v = invert(a, b, math.log(float(l)), math.log(float(h)))
                lo = max(lo, u)
                hi = min(hi, v)
        if lo > hi + 1e-12:
            return 0
    return 1


def clip(x):
    return min(3.0, max(1.1, x))


def transfer(rows, groups, arm):
    updated = {i: x["p"] for i, x in rows.items()}
    children = []
    invalid = 0
    supplied = 0
    for group in groups:
        if not group["children"]:
            continue
        vals = {rows[i]["r"] for i in group["ids"]}
        if len(vals) != 1:
            invalid += 1
            continue
        supplied += 1
        target = clip(next(iter(vals)))
        for i in group["ids"]:
            updated[i] = target
        for node in group["children"]:
            value = {
                "unchanged": node["p"],
                "equal": target,
                "proportion": node["p"] * target / group["p"],
                "learned": math.exp(node["a"] * math.log(target) + node["b"]),
            }[arm]
            for i in node["ids"]:
                updated[i] = clip(value)
                children.append(i)
    hits = {
        i: int(abs(v - x["r"]) * x["y"] / x["r"] <= 3)
        for i, v in updated.items()
        for x in [rows[i]]
    }
    return {
        "ok": int(all(hits.values())),
        "children": len(children),
        "fixed": sum(hits[i] * rows[i]["miss"] for i in children),
        "harmed": sum((1 - hits[i]) * (1 - rows[i]["miss"]) for i in children),
        "supplied": supplied,
        "invalid": invalid,
    }


def assess(items, sig, ref):
    h, d, v, hist, _, _, grade, _, source, trial = items
    if trial["input"] != {k: sig[k] for k in pred.ARCHIVES} or source["input"] != {
        k: sig[k] for k in last.ARCHIVES
    }:
        raise ValueError("Mismatched case")
    base = trial["operations"]["median"]
    if v["commands"]["fused_graph"] != base:
        raise ValueError("Changed roles")
    plan, entry = pred.prev.role.archive.source([h, d], sig)
    obj = entry["drawing"]["geometry"]
    tr = prev.audit.as_trace(hist["proof"][d["owners"]["height"]]["initial"])[
        "correspondence"
    ]
    truth = prev.audit.expected(*prev.audit.reference(ref))
    p = prev.prior
    tgt = p.annotated(
        prev.previous.discrete.base.old.structure(json.loads(ref["geometry_text"])),
        truth=truth,
    )
    targets = [p.rings(tgt, t) for t in (True, False)]
    cache = {}
    scores = {}
    for k in pred.ARMS:
        ops = trial["operations"][k]
        key = compact(ops)
        if key not in cache:
            mapped = prev.audit.score(truth, obj["stitches"], expand(obj, ops), tr)[
                "all"
            ]
            src = p.annotated(p.support.named(plan), ops=ops)
            z = [
                p.match(p.rings(src, t), y)
                for t, y in zip((True, False), targets, strict=True)
            ]
            if mapped["full_side"] != source["directed"]:
                raise ValueError("Changed directions")
            cache[key] = {
                "signed": int(z[0] == 4),
                "exact": int(z[1] == 4),
                "geometric": mapped["full_rule"],
                "changed": int(ops != base),
            }
        scores[k] = cache[key]
    if scores["median"] != grade["scores"]["median"]:
        raise ValueError("Median drift")
    groups = trial["graphs"]["learned"]
    count = trial["pairs"]
    info = {
        "pairs": count,
        "nvar": trial["variable"],
        "stars": len(groups),
        "null": len(trial["graphs"]["shift"]),
        "linked": int(count > len(groups)),
        "disjoint": sum(
            set(u["pair"]).isdisjoint(v["pair"]) for u in groups for v in u["children"]
        ),
        "nonidentity": sum(
            abs(v["a"] - 1) > 1e-5 or abs(v["b"]) > 1e-5
            for u in groups
            for v in u["children"]
        ),
    }
    result = {
        **{k: source[k] for k in ("directed", "included", "group", "unseen", "novel")},
        "sizes": info,
        "scores": scores,
    }
    if not source["directed"]:
        return result
    rows = {x["independent"]: x for x in source["seams"] if x["variable"]}
    ids = sorted(i for u in groups for j in [u, *u["children"]] for i in j["ids"])
    if ids != sorted(rows) or any(rows[i]["p"] != base[i][2] for i in rows):
        raise ValueError("Wrong positions")
    allowed = int(not source["ease"] and not source["fixed"])
    limits = {k: allowed * bound(rows, groups, k) for k in ("learned", "equal")}
    limits["independent"] = allowed * source["policies"]["pair"]["absolute"]
    assisted = {}
    for k in SUPPLIED:
        z = transfer(rows, groups, k)
        z["ok"] *= allowed
        assisted[k] = z
    for k in ("learned", "equal"):
        if (
            max(scores[k]["geometric"], assisted[k]["ok"]) > limits[k]
            or limits[k] > limits["independent"]
        ):
            raise ValueError("Capacity violation")
    return {**result, "limits": limits, "assisted": assisted}


def tables(rows):
    scores = []
    sizes = []
    aids = []
    pairs = []
    for g, n in (
        ("all", 500),
        ("unseen", 111),
        ("novel", 42),
        ("directed", 152),
        ("errors", 55),
        ("included", 10),
    ):
        sub = [
            r
            for r in rows
            if g == "all"
            or (
                r["directed"] and not r["scores"]["median"]["geometric"]
                if g == "errors"
                else r[g]
            )
        ]
        if len(sub) != n:
            raise ValueError("Cohort")
        sizes.append(
            {
                "group": g,
                "n": n,
                **{m: sum(r["sizes"][m] for r in sub) for m in sub[0]["sizes"]},
            }
        )
        for k in pred.ARMS:
            scores.append(
                {
                    "group": g,
                    "arm": k,
                    "n": n,
                    **{
                        m: sum(r["scores"][k][m] for r in sub)
                        for m in (*METRICS, "changed")
                    },
                }
            )
        if g in ("directed", "included", "errors"):
            for k in SUPPLIED:
                aids.append(
                    {
                        "group": g,
                        "arm": k,
                        "n": n,
                        **{
                            m: sum(r["assisted"][k][m] for r in sub)
                            for m in sub[0]["assisted"][k]
                        },
                        **{
                            "bound_" + m: sum(r["limits"][m] for r in sub)
                            for m in sub[0]["limits"]
                        },
                    }
                )
    keys = [(k, m) for k in ("median", "equal", "shift") for m in METRICS]
    delta = np.array(
        [[r["scores"]["learned"][m] - r["scores"][k][m] for k, m in keys] for r in rows]
    )
    ci = cluster([r["group"] for r in rows], delta)
    for (k, m), d, q in zip(keys, delta.T, ci, strict=True):
        pairs.append(
            {
                "control": k,
                "metric": m,
                "gain": int(sum(d > 0)),
                "loss": int(sum(d < 0)),
                **{v: q[v] for v in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")},
            }
        )
    s = {r["arm"]: r for r in scores if r["group"] == "all"}
    a, b = s["learned"], s["median"]
    ok = (
        a["geometric"] >= b["geometric"] + 5
        and a["geometric"] > max(s[k]["geometric"] for k in ("equal", "shift"))
        and a["signed"] >= b["signed"]
        and a["exact"] >= b["exact"]
    )
    t = {r["arm"]: r for r in aids if r["group"] == "directed"}
    z = t["learned"]
    c = next(r for r in sizes if r["group"] == "directed")
    gate = {
        "project": int(ok),
        "compact": int(5 * c["stars"] <= 4 * c["pairs"]),
        "support": int(20 * z["bound_learned"] >= 19 * z["bound_independent"]),
        "children": int(z["fixed"] > z["harmed"]),
        "controls": int(z["ok"] > max(t[k]["ok"] for k in SUPPLIED if k != "learned")),
    }
    gate["edit"] = int(all(v for k, v in gate.items() if k != "project"))
    return {
        "gather_star_" + k + ".csv": v
        for k, v in (
            ("scores", scores),
            ("sizes", sizes),
            ("assisted", aids),
            ("pairs", pairs),
            ("gate", [gate]),
        )
    }


def run(root, paired, refs, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    old = read(root / last.STUDY / "protocol.json")
    if not (
        cfg["code"] == digest(Path(pred.__file__))
        and cfg["spec"] == digest(pred.fit.SPEC)
        and old["code"] == digest(Path(last.__file__))
        and old["refs"] == digest(refs)
        and cfg["paired"] == old["paired"] == digest(paired / "paired.json")
    ):
        raise ValueError("Source changed")
    pop = prev.previous.base.old.cohort(paired, refs)
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "archives": ARCHIVES,
        "paired": cfg["paired"],
        "refs": old["refs"],
        "modules": [
            digest(Path(mod.__file__))
            for mod in (pred, pred.fit, store, prev, last, prev.prior)
        ],
        "helpers": signature(
            (
                "cluster_plan_rules",
                "grade_neutral_joint",
                "audit_ordered_instructions",
                "score_rule_recovery",
                "score_coupled_images",
            )
        ),
    }

    def process(i, items, sig):
        return assess(items, sig, pop[i - 1])

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
