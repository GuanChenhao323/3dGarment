"""Independent scoring of execution and shape after one simulated gather response."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import draw_gather_answer as draw
from experiments.structure import grade_count_conditioned as old

store = draw.store
stats = old.stats
comparison = old.comparison
past = old.past
STUDY = "one_gather_draw_grade"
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
        if src[-1]["value"] is None and any(
            trial["scores"][a] != trial["scores"]["hh"] for a in ("ha", "ah", "aa")
        ):
            raise ValueError("Response leaked into an unanswered case")
        trials[reader] = trial
    return {"trials": trials}


def decision(a, h, bound):
    d = {
        "paired": bound > 0,
        "verified": a["verified"] >= h["verified"],
        "t2": a["t2"] >= h["t2"],
        "cut": a["t1_fail"] <= h["t1_fail"],
        "shape": all(
            a[m] >= h[m] - 2000 * a["n"] for m in ("iou_ppm_sum", "f1_ppm_sum")
        ),
    }
    return {**{k: int(v) for k, v in d.items()}, "recommend": int(all(d.values()))}


def tables(rows):
    out = {}
    for reader in draw.READERS:
        seq = [r["trials"][reader] for r in rows]
        block = old.tables(seq)
        scores = {
            r["arm"]: r
            for r in block["conditioned_count_scores.csv"]
            if r["group"] == "all" and r["stage"] == "final"
        }
        pairs = block["conditioned_count_pairs.csv"]
        for name, values in block.items():
            out.setdefault(
                name.replace("conditioned_count_", "one_gather_draw_"), []
            ).extend({"reader": reader, **r} for r in values)
        for k in ("aa", "ha"):
            (bound,) = [
                r["lo"]
                for r in pairs
                if (r["group"], r["arm"], r["control"], r["metric"])
                == ("all", k, "hh", "joint")
            ]
            result = decision(scores[k], scores["hh"], bound)
            out.setdefault("one_gather_draw_decision.csv", []).append(
                {"reader": reader, "arm": k, **result}
            )
            for same in (0, 1):
                pop = [r for r in seq if r["unchanged_map"] == same]
                delta = []
                for r in pop:
                    x, y = [r["scores"][arm]["final"] for arm in (k, "hh")]
                    delta.append(
                        (
                            x["joint"] - y["joint"],
                            x["t1_fail"] - y["t1_fail"],
                            x["iou_ppm"] >= y["iou_ppm"] and x["f1_ppm"] >= y["f1_ppm"],
                        )
                    )
                out.setdefault("one_gather_draw_changes.csv", []).append(
                    {
                        "reader": reader,
                        "arm": k,
                        "same_map": same,
                        "n": len(pop),
                        "gains": sum(d > 0 for d, _, _ in delta),
                        "losses": sum(d < 0 for d, _, _ in delta),
                        "gains_preserving_both": sum(
                            d > 0 and ok for d, _, ok in delta
                        ),
                        "new_cut_failures": sum(f > 0 for _, f, _ in delta),
                        "cut_repairs": sum(f < 0 for _, f, _ in delta),
                    }
                )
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
