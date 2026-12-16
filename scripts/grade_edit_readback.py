"""Reproduce the original rematching audit, then grade the three sealed controls."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_message_edit import STATUS, audit
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_edit_readback import NEW, PLAN, rows_for, upstream
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from seam_fragments import signature
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

ARMS = ("repeat", "stored", *NEW)
PAIRS = (
    ("stored", "read"),
    ("stored", "visible"),
    ("stored", "default"),
    ("read", "visible"),
    ("stored", "repeat"),
)
FIELDS = ("hit", "full", "same", "failed", "harmed", "cut_fail")
SUBSETS = (
    "coverage",
    "stable",
    "correct",
    "fresh",
    "correct_fresh",
    "complete_correct_fresh",
)


def evaluate(d, e, v, old, blind, ref):
    replay = json.loads(compact(audit(d, e, v, ref)))
    if replay != {
        k: x for k, x in old.items() if k not in ("rank", "source", "tags", "input")
    }:
        raise ValueError("Original rematch changed")
    if (
        blind["status"] != v["status"]
        or old["tags"] != blind["tags"]
        or blind["tags"] != v["tags"]
    ):
        raise ValueError("Different support")
    item = {"status": old["status"]}
    if v["status"] != "ok":
        return item
    base = {
        "repeat": v["steps"]["repeat"],
        "stored": v["steps"]["edit"],
        **blind["steps"],
    }
    stats = {
        "repeat": v["stats"].get("repeat"),
        "stored": v["stats"].get("edit"),
        **blind["stats"],
    }
    item.update(
        floor=blind["floor"],
        solver={
            k: {
                "failed": int(base[k]["status"] != "ok"),
                "cut_fail": (stats.get(k) or {}).get("cut_fail", 0),
            }
            for k in ARMS
        },
    )
    if any((stats.get(k) is None) != bool(item["solver"][k]["failed"]) for k in ARMS):
        raise ValueError("Incomplete replay")
    if old["status"] != "stable":
        return item
    out = {"repeat": old["methods"]["repeat"], "stored": old["methods"]["edit"]}
    # The original audit has two named slots. Swap inputs, never score definitions.
    for a, b in (("read", "visible"), ("default", "stored")):
        runs = {"repeat": a, "edit": b}
        swap = {
            "status": "ok",
            "steps": {t: base[k] for t, k in runs.items()},
            "stats": {t: stats.get(k) for t, k in runs.items()},
        }
        other = json.loads(compact(audit(d, e, swap, ref)))
        if {k: x for k, x in other.items() if k != "methods"} != {
            k: x for k, x in replay.items() if k != "methods"
        }:
            raise ValueError("Changed pre-edit eligibility")
        for t, k in runs.items():
            score = other["methods"][t]
            if (
                score != out.setdefault(k, score)
                or score["failed"] != item["solver"][k]["failed"]
            ):
                raise ValueError("Changed score")
    item.update({k: old[k] for k in ("fresh", "correct", "before", "hold", "complete")})
    item["methods"] = {
        k: {**out[k], "cut_fail": item["solver"][k]["cut_fail"]} for k in ARMS
    }
    return item


def tables(rows, first):
    counts, scores, pairs = [], [], []
    if not first:
        if [r["rank"] for r in rows] != list(range(113, 501)) or any(
            "all" not in r["tags"] for r in rows
        ):
            raise ValueError("Lost denominator")
        stable = [r for r in rows if r["status"] == "stable"]
        if (
            sum("solver" in r for r in rows),
            len(stable),
            sum(r["fresh"] for r in stable),
            sum(r["methods"]["stored"]["hit"] for r in stable),
        ) != (276, 134, 46, 51):
            raise ValueError("Changed study")
    for tag in ("all", "unseen", "new_graph"):
        g = [r for r in rows if tag in r["tags"]]
        if not g:
            continue
        parts = {s: sum(r["status"] == s for r in g) for s in STATUS}
        if sum(parts.values()) != len(g):
            raise ValueError("Unaccounted status")
        eligible = [r for r in g if "solver" in r]
        for m in ARMS:
            counts.append(
                dict(
                    support=tag,
                    method=m,
                    n=len(g),
                    eligible=len(eligible),
                    floor=sum(r["floor"] for r in eligible),
                    **parts,
                    **{
                        f: sum(r["solver"][m][f] for r in eligible)
                        for f in ("failed", "cut_fail")
                    },
                )
            )
        for name in SUBSETS:
            subset = [
                r
                for r in g
                if name == "coverage"
                or (
                    r["status"] == "stable"
                    and (name == "stable" or all(r[k] for k in name.split("_")))
                )
            ]
            if not subset:
                continue
            compare = [r for r in subset if r["status"] == "stable"]
            group = {
                "support": tag,
                "metric": name,
                "n": len(g),
                "selected": len(subset),
                "stable": len(compare),
            }
            for m in ARMS:
                totals = {k: sum(r["methods"][m][k] for r in compare) for k in FIELDS}
                scores.append(dict(**group, method=m, **totals))

            def hits(r, m):
                return r["methods"][m]["hit"] if r["status"] == "stable" else 0

            diff = np.array(
                [[hits(r, a) - hits(r, b) for a, b in PAIRS] for r in subset]
            )
            for (a, b), delta, (mid, lo, hi) in zip(
                PAIRS, diff.T, interval(diff), strict=True
            ):
                pairs.append(
                    dict(
                        **group,
                        method=a,
                        control=b,
                        gain=int(sum(delta == 1)),
                        loss=int(sum(delta == -1)),
                        delta_ppm=int(mid),
                        lo_ppm=int(lo),
                        hi_ppm=int(hi),
                    )
                )
    return {"counts.csv": counts, "scores.csv": scores, "pairs.csv": pairs}


def decision(data):
    def primary(t):
        return [
            x
            for x in data[t + ".csv"]
            if x["support"] == "all" and x["metric"] == "stable"
        ]

    scores = {x["method"]: x for x in primary("scores")}
    (p,) = [
        x
        for x in primary("pairs")
        if x["method"] == "stored" and x["control"] == "read"
    ]
    if p["selected"] != 134:
        raise ValueError("Require full development results")
    return bool(
        p["lo_ppm"] > 0
        and scores["stored"]["hit"] > scores["default"]["hit"]
        and scores["stored"]["full"] >= scores["read"]["full"]
    )


def run(paired, refs, root, first):
    private(root)
    meta, files, links = upstream(root)
    orig, of = inputs(root / "audit_edit", "all", "audit_message_edit")
    blind, bf = inputs(root / "readback_draw", "all", "draw_edit_readback")
    modules = {
        "eval/metrics": orig["metrics"],
        "eval/sewability": orig["transfer"],
        **blind["modules"],
    }
    if not (
        blind["paired"]
        == meta["messages_draw"]["paired"]
        == digest(paired / "paired.json")
        and blind["sources"] == links
        and blind["plan"] == digest(PLAN)
        and orig["execute"] == digest(root / "execute_edit/protocol.json")
        and orig["refs"] == digest(refs)
        and all(digest(Path("sewable", k + ".py")) == x for k, x in modules.items())
    ):
        raise ValueError("Stale parent or grader")
    out = root / "readback_grade"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "plan": blind["plan"],
            "refs": orig["refs"],
            "paired": blind["paired"],
            "modules": modules,
            "sources": {
                **links,
                **{
                    k: digest(root / k / "all/done.json")
                    for k in ("audit_edit", "readback_draw")
                },
            },
            "helpers": {
                **blind["helpers"],
                **orig["helpers"],
                **signature(("draw_edit_readback", "audit_message_edit")),
            },
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "grade_edit_readback")[1]
    saved = {}
    rows = []
    truth = cohort(paired, refs)
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        d, e, v, sig = rows_for(root, files, i)
        old = checked(root / "audit_edit", of, i)
        draw = checked(root / "readback_draw", bf, i)
        if old["input"] != sig["execute_edit"] or draw["input"] != sig:
            raise ValueError("Changed design")
        result = evaluate(d, e, v, old, draw, truth[i - 1])
        row = dict(
            rank=i,
            source=stamp,
            input={**sig, "audit_edit": of[name], "readback_draw": bf[name]},
            tags=old["tags"],
            **result,
        )
        if pilot and i <= 120 and checked(out, pilot, i) != row:
            raise ValueError("Changed pilot")
        record_json(out / name, row)
        rows.append(row)
        saved[name] = digest(out / name)
        if i % 25 == 0:
            print("grade", i, flush=True)
    data = tables(rows, first)
    if not first:
        print("scalar criterion", decision(data), flush=True)
    finish(out, "first" if first else "all", saved, data)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
