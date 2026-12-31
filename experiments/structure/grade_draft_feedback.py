"""Independent scoring of execution and shape after program feedback."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import draw_draft_feedback as draw
from experiments.structure import grade_count_conditioned as old

store = draw.store
stats = old.stats
comparison = old.comparison
past = old.past
STUDY = "draft_feedback_grade"
COUNT = "8f09896981d111a1c258445c2cf9f233900ebf9f62ea88224c2f2b3b594a5d00"


def evaluate(items, sig, ref):
    generated, corner, count, *src = items
    if generated["input"] != {k: sig[k] for k in draw.ARCHIVES} or any(
        count["input"][k] != sig[k] for k in (*draw.timing.ARCHIVES, past.STUDY)
    ):
        raise ValueError("Different controls")
    trials = {}
    for reader in draw.READERS:
        args, _, _ = draw.adapt(src, sig, reader)
        row = {"input": generated["input"], **generated["feedback"][reader]}
        trial = old.evaluate([row, corner, *args], sig, ref)
        if any(
            trial[k] != count[k] for k in ("group", "unseen", "novel", "exact")
        ) or any(
            trial["scores"][a] != count["scores"][a] for a in ("hh", "mode", "equal")
        ):
            raise ValueError("Independent grade changed")
        trials[reader] = trial
    return {
        "trials": trials,
        "count": count["scores"]["aa"],
        "count_shift": count["shift"]["aa"],
    }


def tables(rows):
    out = {}
    flags = {}
    for reader in draw.READERS:
        seq = [r["trials"][reader] for r in rows]
        block = old.tables(seq)
        for name, values in block.items():
            k = name.replace("conditioned_count_", "draft_feedback_")
            for r in values:
                record = {**r}
                for field in ("arm", "control"):
                    if field in record and record[field] in ("aa", "ah", "ha"):
                        record[field] = record[field].replace("a", "f")
                out.setdefault(k, []).append({"reader": reader, **record})
        flags[reader] = block["conditioned_count_gate.csv"][0]["advance"]
    extra = []
    splits = []
    for g, n in stats.SUPPORT.items():
        sub = [r for r in rows if g == "all" or r["trials"]["graph"][g]]
        if len(sub) != n:
            raise ValueError("Wrong subgroup")
        pop = [r["trials"]["graph"] for r in sub]
        a = [r["scores"]["aa"]["final"] for r in pop]
        for key in ("proxy", "count"):
            b = [
                r["trials"]["proxy"]["scores"]["aa"]["final"]
                if key == "proxy"
                else r["count"]["final"]
                for r in sub
            ]
            delta = [
                [x[m] - y[m] for m in stats.METRICS] for x, y in zip(a, b, strict=True)
            ]
            extra.extend(
                {"group": g, "control": key, **p}
                for p in comparison.paired(pop, stats.METRICS, delta)
            )
            if g == "all":
                flags["beats_" + key] = int(
                    sum(x["joint"] for x in a) > sum(x["joint"] for x in b)
                )
        for reader in draw.READERS:
            for step, other in (("aa", "ha"), ("aa", "hh"), ("ha", "hh")):
                pair = [
                    (
                        r["trials"][reader]["scores"][step]["final"],
                        r["trials"][reader]["scores"][other]["final"],
                    )
                    for r in sub
                ]
                rec = {
                    "group": g,
                    "reader": reader,
                    "arm": step.replace("a", "f"),
                    "control": other.replace("a", "f"),
                }
                for k in ("joint", "verified", "t2", "self_pass", "full_rule"):
                    gains = [x for x, y in pair if x[k] and not y[k]]
                    rec[k + "_gain"] = len(gains)
                    rec[k + "_preserved"] = sum(
                        x[k]
                        and not y[k]
                        and x["iou_ppm"] >= y["iou_ppm"]
                        and x["f1_ppm"] >= y["f1_ppm"]
                        for x, y in pair
                    )
                    rec[k + "_cut"] = sum(x["t1_fail"] for x in gains)
                splits.append(rec)
    out["draft_feedback_controls.csv"] = extra
    out["draft_feedback_gains.csv"] = splits
    out["draft_feedback_decision.csv"] = [
        {
            **flags,
            "advance": int(
                flags["graph"] and flags["beats_proxy"] and flags["beats_count"]
            ),
        }
    ]
    return out


def run(root, paired, refs, receipt, full, published):
    cfg = read(root / draw.STUDY / "protocol.json")
    history = read(root / past.STUDY / "protocol.json")
    if (
        cfg["code"] != digest(Path(draw.__file__))
        or cfg["spec"] != digest(draw.SPEC)
        or cfg["paired"] != digest(paired / "paired.json")
        or history["refs"] != digest(refs)
        or history["paired"] != cfg["paired"]
        or history["code"] != digest(Path(past.__file__))
    ):
        raise ValueError("Changed sources")
    tag = {
        "archives": {
            draw.STUDY: receipt,
            past.STUDY: old.HISTORY,
            old.STUDY: COUNT,
            **draw.ARCHIVES,
        },
        "refs": history["refs"],
        "paired": cfg["paired"],
        "spec": cfg["spec"],
        "code": digest(Path(__file__)),
        "modules": [
            digest(Path(q.__file__))
            for q in (old, draw.timing, past, stats, comparison, store)
        ],
        "helpers": signature(
            (
                "grade_neutral_joint",
                "run_free_boundary",
                "score_stitch_vertex",
                "grade_port_stream",
                "score_rule_recovery",
                "score_coupled_images",
                "cluster_plan_rules",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
