"""Independent structural and program coverage of distinct-count image proposals."""

import argparse
import json
from pathlib import Path

import numpy as np
from summarize_visual_mates import interval

from experiments.structure import audit_novel_counts as old
from experiments.structure import count_frontier as src
from experiments.structure import degree_coverage as dc
from experiments.structure import draw_novel_counts as model
from experiments.structure import interface_split as prior

SPEC = src.SPEC
STUDY = "grade_count_frontier"
BASE = {
    **src.ARCHIVES,
    "degree_coverage/grade": old.ARCHIVES["degree_coverage/grade"],
    prior.STUDY: "140c58834f29c650b8dacd6c9418db8f22efc9e2ac54a8afdbb2625776707c27",
}
CONTROLS = ("original", "presence", "degree")
METRICS = ("stitches", "both", "graph", "sewn", "exact", "program")
GROUPS = (("all", 500), ("unseen", 111), ("novel", 42), ("miss", 159))


def rate(items, target, truth):
    decisions = []
    counts = []
    for item in items:
        data = old.shape(item["candidate"]["actions"])
        g = item["plan"]["graph"]
        sizes, pairs = dc.core.structure(g)
        names = dict(zip(data[0], sorted(sizes), strict=True))
        edges = [
            ((names[a[0]], a[1]), (names[b[0]], b[1]), flip) for a, b, flip in data[1]
        ]
        if {names[k]: n for k, n in data[0].items()} != sizes or sorted(
            edges
        ) != sorted(pairs):
            raise ValueError("Instruction addresses changed")
        score = old.compare(data, target)
        level = dc.core.scores(item["plan"], truth)["named"]
        if score["oriented"] != int(level > 0):
            raise ValueError("Signed order mismatch")
        decisions.append(
            {
                "stitches": score["stitches"],
                "both": score["both"],
                "graph": score["incidence"],
                "sewn": score["oriented"],
                "exact": score["exact"],
                "program": int(level >= 4),
                "level": level,
            }
        )
        counts.append(len(data[1]))
    return {
        "items": decisions,
        "counts": counts,
        "scores": {k: max(a[k] for a in decisions) for k in METRICS},
    }


def audit(items, sig, ref):
    fresh, entry, plans, grades, mask = items
    if (
        fresh["input"] != sig[1:3]
        or plans["plan"] != sig[1]
        or grades["input"] != sig[2]
        or mask["input"][2] != sig[1]
        or any(mask[k] != grades[k] for k in ("unseen", "novel"))
    ):
        raise ValueError("Wrong prediction")
    target = old.structure(json.loads(ref["geometry_text"]))
    truth = dc.annotated(target, truth=dc.expected(*dc.reference(ref)))
    outputs = {}
    for arm in CONTROLS:
        records = plans["outputs"][arm]["items"]
        v = rate(records, target, truth)
        b = grades["outputs"][arm]
        if len(records) != 4 or any(
            v["scores"][k] != b["scores"][k]
            for k in ("graph", "sewn", "exact", "program")
        ):
            raise ValueError("Control drift")
        for a, z in zip(v["items"], b["items"], strict=True):
            if any(a[k] != x for k, x in z.items()):
                raise ValueError("Per-plan control drift")
        outputs[arm] = v
    orig = plans["outputs"]["original"]["items"]
    proposed = fresh["items"]
    if proposed[0] != orig[0] or len(entry["candidates"]) != 4:
        raise ValueError("Changed initial plan")
    new = rate(proposed, target, truth)
    if len(new["counts"]) != len(set(new["counts"])) or (len(proposed) == 4) != (
        fresh["stop"] == "width"
    ):
        raise ValueError("Wrong count coverage")

    def paths(items, counts):
        return [
            (n, v["candidate"]["fine"], None)
            for v, n in zip(items, counts, strict=True)
        ]

    src.verify(
        paths(proposed, new["counts"]),
        fresh["history"],
        paths(orig, outputs["original"]["counts"]),
    )
    outputs["distinct"] = new
    if mask["scores"]["four"]["oriented"] != outputs["original"]["scores"]["sewn"]:
        raise ValueError("Different original order")
    return {
        "outputs": outputs,
        "calls": len(fresh["history"]),
        "stop": fresh["stop"],
        "union": mask["scores"]["union"],
        **{k: mask[k] for k in ("miss", "unseen", "novel")},
    }


def decision(e):
    v = e["all", "distinct"]
    return int(
        v["program"] >= e["all", "original"]["program"]
        and e["miss", "distinct"]["new_order"] > 0
        and all(
            v["sewn"] >= e["all", k]["sewn"] + 5
            and e["unseen", "distinct"]["sewn"] > e["unseen", k]["sewn"]
            for k in ("degree", "original")
        )
    )


def tables(rows):
    scores = []
    pairs = []
    index = {}
    for group, n in GROUPS:
        sub = [z for z in rows if group == "all" or z[group]]
        if len(sub) != n:
            raise ValueError("Changed cohort")
        for k in (*CONTROLS, "distinct"):
            sel = [z["outputs"][k] for z in sub]
            s = {m: sum(z["scores"][m] for z in sel) for m in METRICS}
            s.update(
                width=sum(len(z["counts"]) for z in sel),
                variety=sum(len(set(z["counts"])) for z in sel),
                new_order=sum(
                    z["outputs"][k]["scores"]["sewn"] * (1 - z["union"]["oriented"])
                    for z in sub
                ),
                new_total=sum(
                    z["outputs"][k]["scores"]["stitches"] * (1 - z["union"]["stitches"])
                    for z in sub
                ),
            )
            scores.append({"group": group, "n": n, "bank": k, **s})
            index[group, k] = s
        for k in CONTROLS:
            v = [z["outputs"] for z in sub]
            diff = np.array(
                [
                    [z["distinct"]["scores"][m] - z[k]["scores"][m] for m in METRICS]
                    for z in v
                ]
            )
            for f, d, (m, lo, hi) in zip(METRICS, diff.T, interval(diff), strict=True):
                gain = int((d > 0).sum())
                loss = int((d < 0).sum())
                pairs.append(
                    {
                        "group": group,
                        "n": n,
                        "against": k,
                        "metric": f,
                        "gain": gain,
                        "loss": loss,
                        "gain_new_total": sum(
                            int(x > 0 and not z[k]["scores"]["stitches"])
                            for x, z in zip(d, v, strict=True)
                        ),
                        "lost_total": sum(
                            int(x < 0 and not z["distinct"]["scores"]["stitches"])
                            for x, z in zip(d, v, strict=True)
                        ),
                        "diff_ppm": int(m),
                        "lo": int(lo),
                        "hi": int(hi),
                    }
                )
    gate = [
        {
            "n": len(rows),
            "calls": sum(r["calls"] for r in rows),
            "node_limit": sum(r["stop"] == "node_limit" for r in rows),
            "solution_limit": sum(r["stop"] == "solution_limit" for r in rows),
            "exhausted": sum(r["stop"] == "exhausted" for r in rows),
            "pass": decision(index),
        }
    ]
    return {
        "count_frontier_scores.csv": scores,
        "count_frontier_pairs.csv": pairs,
        "count_frontier_gate.csv": gate,
    }


def run(root, paired, refs, published):
    old.private(root)
    pred = root / src.STUDY
    check = old.read(pred / "protocol.json")
    if (
        check["code"] != old.digest(Path(src.__file__))
        or check["spec"] != old.digest(SPEC)
        or check["archives"] != src.ARCHIVES
        or check["paired"] != old.digest(paired / "paired.json")
    ):
        raise ValueError("Prediction drift")
    archives = {src.STUDY: old.digest(pred / "all/done.json"), **BASE}
    arc = [(root / k, old.bind(root / k, h)) for k, h in archives.items()]
    cohort = old.cohort(paired, refs)
    tag = old.read(root / prior.STUDY / "protocol.json")
    if check["paired"] != tag["paired"] or old.digest(refs) != tag["refs"]:
        raise ValueError("Cohort drift")
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": archives,
        "helpers": model.signature(
            (
                "score_anonymous_beam",
                "audit_sewn_order",
                "audit_ordered_instructions",
                "score_stitch_program",
                "score_rule_recovery",
                "summarize_visual_mates",
                "stitch_topology",
            )
        ),
        "extra": [old.digest(Path(m.__file__)) for m in (dc, dc.core, src, prior)],
        "paired": tag["paired"],
        "refs": tag["refs"],
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Changed protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            items = [old.checked(p, idx, i) for p, idx in arc]
            rows.append({"rank": i, "input": sig, **audit(items, sig, cohort[i - 1])})
            if i % 50 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
