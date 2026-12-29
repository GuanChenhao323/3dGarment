"""Attribute losses on four sealed generators, permitting arbitrary maps only for diagnosis."""

import argparse
from collections import Counter
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_incident_drawings as prev
from experiments.structure import height_common_maps as old
from sewable.eval.metrics import match_panels, stitch_f1

draw = prev.draw
plans = draw.plans
grade = prev.control
store = draw.store
STUDY = "tuple_reach"
SPEC = Path("docs/tuple-reach.md")
ARCHIVES = {
    prev.STUDY: "a196370ab43eea756f90daa8202e61c5eb5122b4316a31a538cb281b8b51ce30",
    grade.STUDY: "f5cd5ccdcee9e4a8b00dc73d5a6d2972cc35b9f657703697866e504b437acc1d",
    draw.STUDY: "7b195c42a7640d783ba4c3163f489b355e6db6b3a8e8a9dc70a7689a3d63832c",
    plans.STUDY: "c9a68c015e5c4d323ffdebe0c547d9bdbb7551a6f53e8237f286046a5240fadb",
    "draw_height_programs": "b78431e620a1f460d239ab21b70d7a18a8ac986b700f94e964c993071b839fd9",
    "height_draw": plans.CONTROL,
}
LEVELS = ("count", "graph", "panels", "edges", "complete")
QUERIES = {
    "graph": "graph",
    "roles": "height",
    "program": "mode",
    "executed": "height_length",
    "lookup": "mode_length",
}


def bits(s, t, truth, ops, lengths):
    k, d, v, r = truth[old.pair(*t)]
    a = s[t.index(d)]
    pred = old.agreement(k, v, r, ops[0][s], a)
    if not pred.get("side"):
        roles = 0
    else:
        roles = 1
    m = old.mask(s, t, truth, ops, lengths)
    return roles | ((m & 1) << 1) | (m & 4) | ((m & 2) << 2)


def compatible(links, truth, mapping):
    def key(a, b):
        return tuple(sorted((a, b)))

    if any(a[0] not in mapping for s in links for a in s):
        return False
    return Counter(key(mapping[a[0]], mapping[b[0]]) for a, b in links) == Counter(
        key(a[0], b[0]) for a, b in truth
    )


def one(entry, plan, arm, top, score, gt, truth, cache):
    if not score["valid"] or not top["valid"]:
        raise ValueError("Changed sealed support")
    clone = {
        **entry,
        **{
            k: {
                "height_" + policy: entry[k][arm + "_" + policy]
                for policy in old.READERS
            }
            for k in ("rules", "solutions")
        },
    }
    links, ops, lengths, states, n = old.replay(clone, plan)
    if (states["predicted"] == "ok") != bool(score["self_pass"]):
        raise ValueError("Self check drift")
    w = old.maps.search(links, truth, lambda s, t: bits(s, t, truth, ops, lengths))
    cert = {k: [w[q][s] for s in links] for k, q in QUERIES.items() if q in w}
    if bool(w and n == len(gt.panels)) != bool(top["incidence"]):
        raise ValueError("Structural mismatch")
    if (
        score["joint"]
        and "executed" not in cert
        or score["full_rule"]
        and "program" not in cert
    ):
        raise ValueError("Missing command witness")
    level = int(len(links) == len(truth))
    pairs = []
    if w:
        level = 2
        if score["complete"]:
            level = 4
        else:
            obj = entry["drawing"]["geometry"]
            key = old.compact(obj)
            if key not in cache:
                p = old.parse_output(key, "geometry")[0]
                match = match_panels(p, gt)
                cache[key] = (match["pairs"], stitch_f1(p, gt, matching=match)["tp"])
            pairs, tp = cache[key]
            if tp != score["matched"]:
                raise ValueError("Initial assignment drift")
            if compatible(links, truth, {a: b for a, b, _ in pairs}):
                level = 3
    elif score["complete"]:
        raise ValueError("Lost complete match")
    return {
        "stage": level,
        "panel_pairs": pairs,
        "witness": cert,
        "metrics": {
            **{k: int(k in cert) for k in QUERIES},
            **{k: top[k] for k in ("incidence", "oriented", "exact")},
            **{
                k: score[k]
                for k in (
                    "complete",
                    "full_rule",
                    "self_pass",
                    "verified",
                    "t2",
                    "joint",
                )
            },
            "ordered_plan_with_program": int(top["oriented"] and "program" in cert),
        },
    }


def evaluate(items, sig, ref):
    out, top, new, ps, old_d, old_p = items
    if (
        any(out["input"][k] != sig[k] for k in list(ARCHIVES)[1:])
        or top["input"][plans.STUDY] != sig[plans.STUDY]
        or new["input"][plans.STUDY] != sig[plans.STUDY]
    ):
        raise ValueError("Mixed archive")
    gt = old.reference(ref)
    truth = old.expected(*gt)
    results = {}
    cache = {}
    for arm in prev.ARMS:
        d, p = (old_d, old_p) if arm == "height" else (new, ps)
        entry = d["entries"][d["owners"][arm]]
        results[arm] = one(
            entry,
            p["plans"][arm],
            arm,
            top["outputs"][arm],
            out["scores"][arm]["predicted"],
            gt[0],
            truth,
            cache,
        )
    results["union"] = {
        "stage": max(t["stage"] for t in results.values()),
        "metrics": {
            k: max(t["metrics"][k] for t in results.values())
            for k in results["height"]["metrics"]
        },
    }
    return {**{k: out[k] for k in ("group", "unseen", "novel")}, "arms": results}


def tables(rows):
    totals = []
    for g, n in old.SUPPORT.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Support changed")
        for a in (*prev.ARMS, "union"):
            block = [r["arms"][a] for r in seq]
            m = {k: sum(z["metrics"][k] for z in block) for k in block[0]["metrics"]}
            stages = Counter(z["stage"] for z in block)
            if stages[4] != m["complete"] or n - stages[0] - stages[1] != m["graph"]:
                raise ValueError("Not nested")
            totals.append(
                dict(
                    group=g,
                    arm=a,
                    n=n,
                    **{"fail_" + k: stages[j] for j, k in enumerate(LEVELS[:-1])},
                    **m,
                )
            )
    union = next(r for r in totals if r["group"] == "novel" and r["arm"] == "union")
    return {
        "tuple_reach.csv": totals,
        "tuple_reach_gate.csv": [
            {"program": union["program"], "audit_edits": int(union["program"] < 4)}
        ],
    }


def run(root, paired, refs, full, published):
    cfg = read(root / prev.STUDY / "protocol.json")
    if (
        any(cfg["archives"][k] != ARCHIVES[k] for k in list(ARCHIVES)[1:])
        or cfg["code"] != digest(Path(prev.__file__))
        or cfg["paired"] != digest(paired / "paired.json")
        or cfg["refs"] != digest(refs)
    ):
        raise ValueError("Parent drift")
    tag = {
        "archives": ARCHIVES,
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "modules": [
            digest(Path(x.__file__)) for x in (prev, old, old.maps, store, draw, grade)
        ],
        "helpers": signature(
            (
                "program_relabeling",
                "resolve_program_symmetry",
                "score_rule_recovery",
                "free_boundary_lengths",
                "score_stitch_program",
                "solve_local_seam_graph",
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
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
