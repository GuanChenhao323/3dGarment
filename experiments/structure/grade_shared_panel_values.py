"""Independent amount grading at the initial generated seam correspondence."""

import argparse
from pathlib import Path

from cluster_plan_rules import cluster
from predict_stitch_program import digest, read
from score_rule_recovery import expected, score

from experiments.structure import shared_panel_values as draw

base = draw.base
STUDY = "grade_shared_panel_values"
HEIGHT = "grade_height_programs"
CONTROL = "e0c8d4dbcc17e9202f98049318f3b197a9edeedefa334137fd42cc6af8472073"
ARMS = (*draw.ARMS, "ceiling")
METRICS = ("full_rule", "three", "ease", "gather")


def ceiling(labels, ops, supply, stitches, trace):
    targets = {}
    for s, v in zip(stitches, trace, strict=True):
        if v["source"] == "gt_match":
            targets[draw.pair(*s[:2])] = labels[draw.pair(*v["gt"])]
    out = []
    for o, menu in zip(ops, supply, strict=True):
        info = targets.get(draw.pair(*o[1:3]))
        val = o[3] if len(o) > 3 else None
        if info and info[0] == o[0] and val is not None:
            val = min([val, *menu], key=lambda x: abs(x - info[2]))
        out.append(val)
    return out


def assess(inputs, plan, trace, labels, history, hitkey):
    if inputs is None:
        if plan is not None or not history["generation_rejected"]:
            raise ValueError("Changed rejection")
        ops, stitches = [], []
        plan = {"values": {k: [] for k in draw.ARMS}, "supply": []}
    else:
        p, ops = inputs
        stitches = [(s.a, s.b, s.flip) for s in p.stitches]
    values = plan["values"]
    if values["original"] != [o[3] if len(o) > 3 else None for o in ops]:
        raise ValueError("Original amounts changed")
    results = {}
    best = ceiling(labels, ops, plan["supply"], stitches, trace)
    for name, v in {**values, "ceiling": best}.items():
        steps = []
        changes = 0
        for o, x, menu in zip(ops, v, plan["supply"], strict=True):
            if x is None:
                if len(o) != 3:
                    raise ValueError("Missing amount")
                steps.append(o)
            else:
                if x != o[3]:
                    if x not in menu:
                        raise ValueError("Value unavailable")
                    changes += 1
                steps.append([*o[:3], x])
        z = score(labels, stitches, steps, trace)
        a = z["all"]
        if (
            a["match"] != history["matched"]
            or a["complete"] != history["complete"]
            or (
                name == "original"
                and (
                    a["three"] != history[hitkey]
                    or a["full_rule"] != history["full_rule"]
                )
            )
        ):
            raise ValueError("Different correspondence")
        results[name] = {
            **{
                k: a[k]
                for k in ("match", "complete", "full_side", "full_rule", "three")
            },
            "changed": changes,
            "ease": z["ease"]["three"],
            "gather": z["gather"]["three"],
            "equal": z["seam_equal"]["three"],
            "rejected": int(inputs is None),
            "no_match": int(inputs is not None and not a["match"]),
        }
    for v in results.values():
        if (
            any(v[k] > results["ceiling"][k] for k in METRICS)
            or v["full_side"] != results["original"]["full_side"]
        ):
            raise ValueError("Inconsistent ceiling")
    return results


def tables(rows):
    out = []
    pairs = []
    for group, n in draw.prior.COHORTS:
        seq = [r for r in rows if group == "all" or r[group]]
        if len(seq) != n:
            raise ValueError("Different cohort")
        for k in ("height", "program"):
            for a in ARMS:
                common = {"group": group, "source": k, "method": a, "n": n}
                vals = [r[k][a] for r in seq]
                out.append({**common, **{m: sum(x[m] for x in vals) for m in vals[0]}})
                if a == "original":
                    continue
                for b in ["original", "shift"] if a == "near" else ["original"]:
                    diff = [[r[k][a][m] - r[k][b][m] for m in METRICS] for r in seq]
                    for m, d, x in zip(
                        METRICS,
                        zip(*diff, strict=True),
                        cluster([r["group"] for r in seq], diff),
                        strict=True,
                    ):
                        pairs.append(
                            {
                                **common,
                                "control": b,
                                "metric": m,
                                "gains": sum(1 for v in d if v > 0),
                                "losses": sum(1 for v in d if v < 0),
                                **{
                                    j: x[j]
                                    for j in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                                },
                            }
                        )
    return {"shared_value_scores.csv": out, "shared_value_pairs.csv": pairs}


def run(root, val, adr, refs, receipt, full, published):
    hashes, get, _, _, texts, pop = base.load_sources(val, adr, refs)
    cfg = read(root / draw.STUDY / "protocol.json")
    height = read(root / HEIGHT / "protocol.json")
    if (
        cfg["code"] != digest(Path(draw.__file__))
        or cfg["spec"] != digest(draw.SPEC)
        or cfg["draw8"] != hashes["draw8"]
        or height["refs"] != digest(refs)
        or height["paired"] != cfg["paired"]
    ):
        raise ValueError("Source drift")
    tag = {
        "spec": cfg["spec"],
        "code": digest(Path(__file__)),
        "archives": {draw.STUDY: receipt, **draw.ARCH, HEIGHT: CONTROL},
        "inputs": hashes,
        "refs": digest(refs),
        "helpers": base.signature(
            ("score_rule_recovery", "cluster_plan_rules", "paired8_transfer")
        ),
    }

    def process(i, items, sig):
        v, x, h = items
        r, g, key = get(i)
        if (
            v["input8"] != key["draw8"]
            or h["input"]["draw_height_programs"] != v["input"]["draw_height_programs"]
            or h["input"]["draw_height_programs"] != sig["draw_height_programs"]
        ):
            raise ValueError("Changed drawing")
        labels = expected(*base.reference(pop[i - 1]))
        a = draw.program(r["drawings"]["program"], texts["program"][i - 1])
        score8 = assess(
            a,
            v["program"],
            g["proof"]["program"]["initial"] if a else [],
            labels,
            g["results"]["program_emitted"],
            "correct",
        )
        t = h["proof"][x["owners"]["height"]]["initial"]["correspondence"]
        small = assess(
            draw.height(x),
            v["height"],
            t,
            labels,
            h["scores"]["height"]["predicted"],
            "hits",
        )
        return {
            "group": h["group"],
            "unseen": h["unseen"],
            "novel": h["novel"],
            "familiar_graph": int(h["unseen"] and not h["novel"]),
            "height": small,
            "program": score8,
        }

    if full:
        draw.store.old.base.check(root / STUDY, "first")
    draw.store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr", "refs"):
        cli.add_argument(k, type=Path)
    cli.add_argument("receipt")
    for k in ("--full", "--published"):
        cli.add_argument(k, action="store_true")
    run(**vars(cli.parse_args()))
