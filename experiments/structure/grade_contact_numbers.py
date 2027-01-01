"""Check mixture interventions without changing any correspondence or cohort."""

import argparse
import json
from pathlib import Path

from cluster_plan_rules import cluster
from paired8_transfer import load_sources, reference
from predict_stitch_program import digest, read
from score_rule_recovery import expected, score

from experiments.structure import contact_numbers as draw
from experiments.structure import grade_incident_free as free

STUDY = "contact_numbers_grade"
ordered = draw.height.ordered
METRICS = ("signed", "exact", "named", "hits")
FREE = ("full_rule", "three", "ease", "gather")
PREVIOUS = "a00386bd616d0519a086e4238867a0955d363d5f180b0d6bc5b85867320e9cd4"
DRAWINGS = "4b11004440b3caef9d3fdd10cff0609ae952772ff2181e3f38c54b5c05828dd4"


def plans(p, d, ref, old, raw):
    gt = ordered.structure(json.loads(ref["geometry_text"]))
    truth = ordered.expected(*ordered.reference(ref))
    target = ordered.annotated(gt, truth=truth)
    parts = ordered.rings(target, True), ordered.rings(target, False)
    results = {}
    cache = {}
    for k in draw.SOURCES:
        if d[k]["original"] != raw["commands"][k + "_layout"]:
            raise ValueError("Changed original")
        base = old["scores"][k + "_layout"]
        results[k] = {}
        for arm in draw.ARMS:
            ops = d[k][arm]
            token = json.dumps(ops)
            if token not in cache:
                cache[token] = draw.height.scoring.mark(p, ops, gt, truth, parts)
            z = cache[token]
            if arm == "original" and z != base:
                raise ValueError("Baseline mismatch")
            if any(
                z[m] != base[m]
                for m in ("kind", "side", "exact_kind", "exact_side", "role_edits", "n")
            ):
                raise ValueError("Role mismatch")
            results[k][arm] = z
    return results


def drawings(i, pred, prior, texts, ref, source):
    d, g, h = source(i)
    if pred["input8"] != h["draw8"]:
        raise ValueError("Different drawings")
    labels = expected(*reference(ref))
    results = {}
    for a, method in draw.BASES.items():
        actions = pred["drawings"][a]
        failed = actions is None
        missing = actions == {}
        item = d["drawings"][a]
        if failed != ("invalid" in item):
            raise ValueError("Rejected differently")
        if actions and actions["original"] != draw.get(item, method)["operations"]:
            raise ValueError("Baseline changed")
        links = [] if failed else g["proof"][a]["initial"]
        seams = [] if failed else json.loads(texts[a][i - 1])["stitches"]
        prev = prior[a]["named" if a == "geometry" else "emitted"]
        results[a] = {}
        for arm in draw.ARMS:
            z = score(labels, seams, actions[arm] if actions else [], links)
            v = z["all"]
            r = {
                **{k: v[k] for k in free.TOTAL},
                "rejected": int(failed),
                "missing_ops": int(missing),
                "no_match": int(not failed and not v["match"]),
                **{k: z[k]["three"] for k in ("seam_equal", "ease", "gather")},
            }
            if any(r[k] != prev[k] for k in r if arm == "original" or k not in FREE):
                raise ValueError("Operand assignment or baseline mismatch")
            results[a][arm] = r
    return results


def evaluate(i, items, sig, refs, source, texts, pop):
    pred, h, raw, old, prior = items
    if (
        any(x["rank"] != i for x in items)
        or any(pred["input"][k] != sig[k] for k in (draw.HEIGHT, draw.COMMANDS))
        or old["input"][draw.COMMANDS] != sig[draw.COMMANDS]
        or any(old[k] != prior[k] for k in ("group", "unseen", "novel"))
    ):
        raise ValueError("Different cohort")
    return {
        **{k: old[k] for k in ("group", "unseen", "novel")},
        **plans(h["plans"]["height"], pred["plans"], refs[i - 1], old, raw),
        **drawings(i, pred, prior, texts, pop[i - 1], source),
    }


def tables(rows):
    pairs = []
    totals = {}
    gate = []
    for group, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        sub = [r for r in rows if group == "all" or r[group]]
        if len(sub) != n:
            raise ValueError("Wrong denominator")
        for src in (*draw.SOURCES, *draw.BASES):
            for arm in draw.ARMS:
                totals[group, src, arm] = {
                    "group": group,
                    "source": src,
                    "arm": arm,
                    "designs": n,
                    **{k: sum(r[src][arm][k] for r in sub) for k in sub[0][src][arm]},
                }
            keys = [
                (a, k)
                for a in draw.ARMS
                if a != "joint"
                for k in (METRICS if src in draw.SOURCES else FREE)
            ]
            diff = [[r[src]["joint"][k] - r[src][a][k] for a, k in keys] for r in sub]
            ci = cluster([r["group"] for r in sub], diff)
            for (a, k), v, z in zip(keys, zip(*diff, strict=True), ci, strict=True):
                pairs.append(
                    {
                        "group": group,
                        "source": src,
                        "control": a,
                        "metric": k,
                        "gain": sum(x > 0 for x in v),
                        "loss": sum(x < 0 for x in v),
                        "net": sum(v),
                        **{
                            x: z[x] for x in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
    for src in (*draw.SOURCES, *draw.BASES):
        planner = src in draw.SOURCES
        k = "signed" if planner else "full_rule"
        z = totals["all", src, "joint"]
        diffs = {a: z[k] - totals["all", src, a][k] for a in draw.ARMS if a != "joint"}
        positive = (
            next(
                r["lo_ppm"]
                for r in pairs
                if r["group"] == "all"
                and r["source"] == src
                and r["control"] == "original"
                and r["metric"] == k
            )
            > 0
        )
        new = totals["novel", src, "joint"][k]
        if planner:
            promote = (
                diffs["original"] >= 5
                and positive
                and z["exact"] >= totals["all", src, "original"]["exact"]
                and new >= 1
            )
        else:
            promote = diffs["original"] >= 2 and min(diffs.values()) >= 1
        gate.append(
            {
                "source": src,
                **diffs,
                "novel": new,
                "positive": int(positive),
                "expand": int(promote),
            }
        )
    return {
        "contact_numbers_" + name + ".csv": v
        for name, v in (
            ("plans", [r for r in totals.values() if r["source"] in draw.SOURCES]),
            ("drawings", [r for r in totals.values() if r["source"] in draw.BASES]),
            ("pairs", pairs),
            ("gate", gate),
        )
    }


def run(root, paired, refs, val, adr, receipt, full, published):
    cfg = read(root / draw.STUDY / "protocol.json")
    hashes, source, _, _, texts, pop = load_sources(val, adr, refs)
    if not (
        cfg["spec"] == digest(draw.SPEC)
        and cfg["code"] == digest(Path(draw.__file__))
        and cfg["paired"] == digest(paired / "paired.json")
        and hashes["draw8"] == cfg["archive"]
        and digest(refs) == read(root / draw.height.STUDY / "protocol.json")["refs"]
    ):
        raise ValueError("Different source")
    cohort = ordered.cohort(paired, refs)
    tag = {
        "code": digest(Path(__file__)),
        "inputs": hashes,
        "paired": cfg["paired"],
        "refs": digest(refs),
        "archives": {
            draw.STUDY: receipt,
            **cfg["archives"],
            draw.height.STUDY: PREVIOUS,
            free.STUDY: DRAWINGS,
        },
    }
    if full:
        draw.store.old.base.check(root / STUDY, "first")
    draw.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(i, items, sig, cohort, source, texts, pop),
        tables,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "val", "adr"):
        cli.add_argument(k, type=Path)
    cli.add_argument("receipt")
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
