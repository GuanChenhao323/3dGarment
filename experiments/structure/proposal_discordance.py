"""Reconcile independent geometry and full instruction gains on identical prompts."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from cluster_plan_rules import cluster
from predict_stitch_program import digest, read

from experiments.structure import grade_paired_proposals as old
from experiments.structure import protection_groups as groups

STUDY = "proposal_discordance"
SPEC = Path("docs/proposal-discordance.md")
CHECK = Path("reports/two_proposal_pairs.csv")
ARCH = {
    old.STUDY: "46262376305a7bf7f53ab992a02b5f445558d1d03e64336e5f66eb25941d5264",
    "grade_supervision": old.GRADES,
}
METRICS = ("verified", "joint")
SYSTEMS = ("predicted", "lookup", "direct")


def reason(x):
    if not x["complete"]:
        return "incomplete"
    if not x["t2"]:
        return "t2"
    if x["t1_fail"]:
        return "cut"
    if x["over"]:
        return "residual"
    if not x["verified"]:
        return "rematch"
    return "pass"


def outcome(plan, spatial, auto, system):
    family = "direct" if system == "direct" else "learned"
    policy = "predicted" if system == "predicted" else "lookup"
    pair = plan["pairs"][family][policy]
    i = pair["pick"]["spatial"]
    left, right = old.draw.PAIRS[family]
    if i:
        x = auto["results"][
            right + ("_emitted" if system == "predicted" else "_procedure")
        ]
        hits = x["correct"]
    else:
        x = spatial["scores"][left]["predicted" if system == "predicted" else "mode"]
        hits = x["hits"]
    v = pair["values"][i]
    if (
        any(x[k] != v[k] for k in ("full_rule", "verified", "joint", "complete", "t2"))
        or x.get("self_pass", x.get("own")) != v["own"]
    ):
        raise ValueError("Wrong candidate")
    why = reason(x)
    errors = x["matched"] - hits if v["complete"] else -1
    if (
        (why == "pass") != bool(v["verified"])
        or (errors == 0) != bool(v["full_rule"])
        or (v["joint"] != v["verified"] * v["full_rule"] * v["own"])
    ):
        raise ValueError("Inconsistent endpoint")
    return {
        "auto": i,
        "why": why,
        "errors": errors,
        **{k: v[k] for k in ("verified", "full_rule", "own", "joint")},
    }


def profile(t):
    return "v{verified}_f{full_rule}_s{own}".format(**t)


def tables(rows):
    with CHECK.open(encoding="ascii") as f:
        before = {
            (t["b"], t["metric"]): t
            for t in csv.DictReader(f)
            if t["group"] == "all" and t["a"] == "learned_predicted_spatial"
        }
    out = []
    counts = []
    for control in SYSTEMS[1:]:
        pairs = [(x["predicted"], x[control]) for x in rows]
        diff = [[a[k] - b[k] for k in METRICS] for a, b in pairs]
        freq = Counter(
            (
                profile(a),
                profile(b),
                a["why"],
                b["why"],
                a["errors"],
                b["errors"],
                a["auto"],
                b["auto"],
            )
            for a, b in pairs
            if any(a[k] != b[k] for k in METRICS)
        )
        for (a, b, x, y, e, f, i, j), n in sorted(freq.items()):
            counts.append(
                {
                    "control": control,
                    "predicted": a,
                    "comparison": b,
                    "why_pred": x,
                    "why_control": y,
                    "errors_pred": e,
                    "errors_control": f,
                    "auto_pred": i,
                    "auto_control": j,
                    "n": n,
                }
            )
        key = (
            "learned_lookup_spatial" if control == "lookup" else "direct_lookup_spatial"
        )
        for name, n in (("contour", 325), ("sewn", 262)):
            labels = [r[name] for r in rows]
            ci = cluster(labels, diff)
            for m, v, vals in zip(METRICS, ci, zip(*diff, strict=True), strict=True):
                prev = before[key, m]
                item = {
                    "control": control,
                    "group": name,
                    "metric": m,
                    "up": sum(x > 0 for x in vals),
                    "down": sum(x < 0 for x in vals),
                    **v,
                }
                check = ["up", "down", "delta_ppm"]
                if name == "contour":
                    check += ["groups", "positive", "negative", "lo_ppm", "hi_ppm"]
                if v["groups"] != n or any(int(prev[k]) != item[k] for k in check):
                    raise ValueError("Group mismatch")
                out.append(item)
    return {"proposal_discordance.csv": counts, "proposal_group_checks.csv": out}


def run(root, val, adr, refs, full, published):
    hashes, get, *_ = old.base.load_sources(val, adr, refs)
    meta = read(root / old.STUDY / "protocol.json")
    folder = root / groups.GROUP
    cfg = read(folder / "protocol.json")
    if not (
        meta["sources"] == hashes == cfg["inputs"]
        and meta["references"] == cfg["refs"] == digest(refs)
        and meta["code"] == digest(Path(old.__file__))
    ):
        raise ValueError("Source mismatch")
    h = groups.ARCHIVES[groups.GROUP]
    idx = groups.prev.src.src.bind(folder, h)
    tag = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "archives": ARCH,
        "labels": h,
        "pairs": digest(CHECK),
        "sources": hashes,
        "bootstrap": digest(Path("scripts/cluster_plan_rules.py")),
    }

    def process(i, items, sig):
        plan, spatial = items
        _, grade, source = get(i)
        file = folder / f"case_{i:03d}.json"
        if (
            digest(file) != idx[file.name]
            or plan["input"]["grade_supervision"] != sig["grade_supervision"]
        ):
            raise ValueError("Row mismatch")
        lab = read(file)
        if lab["input"] != source or lab["rank"] != i:
            raise ValueError("Changed image")
        return {
            "contour": lab["contour"],
            "sewn": lab["sewn"],
            "label_hash": idx[file.name],
            **{s: outcome(plan, spatial, grade, s) for s in SYSTEMS},
        }

    if full:
        old.store.old.base.check(root / STUDY, "first")
    old.store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr", "refs"):
        cli.add_argument(k, type=Path)
    for k in ("--full", "--published"):
        cli.add_argument(k, action="store_true")
    run(**vars(cli.parse_args()))
