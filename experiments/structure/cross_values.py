"""Exchange numbers on agreed operations without changing a role or a stitch."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from fit_stitch_address_table import config
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from experiments.structure import evaluate_walk as base

SPEC = Path("docs/traversal-values.md")
INPUT = "01c4e9b8bd19b05267d9eb1de1119fde46c72a1067505a33fda1f9bbae9cfe28"
GRADES = "50ceec84ed0cde5e17fdd62d2034f244a4cb97506499050db7bf59b65a0d91c5"
CHANGES = {"forward": "named", "reverse": "gap", "ease": "named", "gather": "named"}
METHODS = ("named", "gap", *CHANGES)


def role(op):
    return op[:2] if op else None


def exchange(named, gap):
    out = {k: [] for k in CHANGES}
    equal = True
    for n, g in zip(named, gap, strict=True):
        agree = role(n) == role(g)
        equal &= agree
        for k, src in CHANGES.items():
            a, b = (n, g) if src == "named" else (g, n)
            change = agree and a and (k in ("forward", "reverse") or a[0] == k)
            out[k].append(b if change else a)
    return equal, out


def proposed(r):
    n, g = ([u[0] for u in r["policies"][k]] for k in ("named", "gap"))
    same, new = exchange(n, g)
    return {"rank": r["rank"], "agree": same, "changed": new}


def score(r, t, truth, original):
    if base.evaluate(truth, r) != original or t != proposed(r):
        raise ValueError("Changed predictions or old scores")
    rows = {m: [o[0] for o in r["policies"][m]] for m in ("named", "gap")}
    for k, v in t["changed"].items():
        if list(map(role, v)) != list(map(role, rows[CHANGES[k]])):
            raise ValueError("Changed role")
        rows[k] = v
    panels = {p["name"]: p for p in truth["panels"]}
    lengths = []
    for value, (a, b, _) in zip(truth["relations"], truth["stitches"], strict=True):
        if value:
            p, i = (a, b)[1 - value[1]]
            lengths.append(float(base.curve(panels[p], i).length()))
        else:
            lengths.append(0.0)
    hits = {
        m: int(
            all(
                base.quality(v, o, l) == 3
                for v, o, l in zip(truth["relations"], ops, lengths, strict=True)
            )
        )
        for m, ops in rows.items()
    }
    if any(hits[m] != original["scores"][m]["full"] for m in ("named", "gap")):
        raise ValueError("Control mismatch")
    if t["agree"] and (
        rows["forward"] != rows["gap"] or rows["reverse"] != rows["named"]
    ):
        raise ValueError("Wrong exchange")
    return {
        **{k: r[k] for k in ("rank", "unseen", "group")},
        "agree": t["agree"],
        "hits": hits,
        "edits": {
            k: sum(a != b for a, b in zip(rows[k], rows[m], strict=True))
            for k, m in CHANGES.items()
        },
    }


def partition(rows):
    out = []
    for a, b in (("gap", "named"), ("named", "gap")):
        tag = "forward" if b == "named" else "reverse"
        d = [v for v in rows if v["hits"][a] and not v["hits"][b]]
        if any(v["hits"][tag] != int(v["agree"]) for v in d):
            raise ValueError("Inconsistent attribution")
        out.append(
            {
                "winner": a,
                "exclusive": len(d),
                "agree": sum(v["agree"] for v in d),
                "disagree": sum(not v["agree"] for v in d),
            }
        )
    return out


def tables(rows):
    effects = []
    counts = []
    cuts = partition(rows)
    if (
        len(rows) != 1600
        or [x["exclusive"] for x in cuts] != [63, 49]
        or sum(r["unseen"] for r in rows) != 282
    ):
        raise ValueError("Changed study")
    for support in ("all", "unseen", "agree", "disagree"):
        g = [
            r
            for r in rows
            if support == "all"
            or (not r["agree"] if support == "disagree" else r[support])
        ]
        for m in METHODS:
            counts.append(
                {
                    "support": support,
                    "n": len(g),
                    "reader": m,
                    "full": sum(r["hits"][m] for r in g),
                    "modified": sum(r["edits"].get(m, 0) > 0 for r in g),
                    "joins_changed": sum(r["edits"].get(m, 0) for r in g),
                }
            )
        d = np.array(
            [[r["hits"][m] - r["hits"][ctrl] for m, ctrl in CHANGES.items()] for r in g]
        )
        for (m, ctrl), col, ci in zip(
            CHANGES.items(), d.T, cluster([r["group"] for r in g], d), strict=True
        ):
            effects.append(
                {
                    "support": support,
                    "n": len(g),
                    "method": m,
                    "control": ctrl,
                    "gain": int((col > 0).sum()),
                    "loss": int((col < 0).sum()),
                    **{k: ci[k] for k in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")},
                }
            )
    a, u = [
        r
        for r in effects
        if r["method"] == "forward" and r["support"] in ("all", "unseen")
    ]
    gate = int(
        a["gain"] - a["loss"] >= 16 and a["lo_ppm"] > 0 and u["gain"] >= u["loss"]
    )
    return {
        "valuewalk_counts.csv": counts,
        "valuewalk_pairs.csv": effects,
        "valuewalk_split.csv": cuts,
        "valuewalk_gate.csv": [{"replicate": gate}],
    }


def run(paired, root, stage, first, published):
    private(root)
    parent = root / "pair_walk/main"
    meta = read(parent / "protocol.json")
    base.check(parent, "blind")
    if (
        digest(parent / "blind/done.json") != INPUT
        or meta["reader"] != digest(Path(base.walk.__file__))
        or meta["code"] != digest(Path(base.__file__))
        or meta["program"] != config(paired)
        or meta["helpers"] != signature(meta["helpers"])
        or first
        and published
    ):
        raise ValueError("Wrong inputs")
    out = root / "walk_cross"
    out.mkdir(exist_ok=True)
    stamp = {"code": digest(Path(__file__)), "study": INPUT, "spec": digest(SPEC)}
    if first and stage == "predict":
        record_json(out / "protocol.json", stamp)
    elif read(out / "protocol.json") != stamp:
        raise ValueError("Changed experiment")
    if not first:
        base.check(out, "pilot_grade")
        base.check(out, "pilot_predict")
    part = ("pilot_" if first else "") + stage
    if published:
        base.check(out, part)
    n = 16 if first else 1600
    pred = read(parent / "prediction.json")["rows"][:n]
    if stage == "predict":
        data = [proposed(r) for r in pred]
        metrics = {}
    else:
        p = "pilot_predict" if first else "predict"
        base.check(out, p)
        base.check(parent, "all")
        if digest(parent / "all/done.json") != GRADES:
            raise ValueError("Wrong controls")
        exchanges = read(out / (p + ".json"))
        original = read(parent / "outcomes.json")[:n]
        data = []
        for r, t, old, (i, key, g) in zip(
            pred,
            exchanges,
            original,
            base.rows(paired, "program", 6400, 6400 + n),
            strict=True,
        ):
            if (
                r["rank"] != i
                or r["id"] != key
                or base.fingerprint(base.walk.shell(g)) != r["shell"]
            ):
                raise ValueError("Unpaired example")
            data.append(score(r, t, g, old))
        metrics = {} if first else tables(data)
    if not first and read(out / ("pilot_" + stage + ".json")) != data[:16]:
        raise ValueError("Pilot changed")
    path = out / (part + ".json")
    if published:
        if data != read(path):
            raise ValueError("Replay changed")
    else:
        record_json(path, data)
        files = {path.name: digest(path)}
        if stage == "grade":
            files[p + "/done.json"] = digest(out / p / "done.json")
        finish(out, part, files, metrics)
    for k, v in metrics.items():
        q = out / part / k
        if (
            q.read_bytes() != render(v)
            or published
            and Path("reports", k).read_bytes() != render(v)
        ):
            raise ValueError("Table changed")
        print(k, digest(q))
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paired", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=("predict", "grade"))
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
