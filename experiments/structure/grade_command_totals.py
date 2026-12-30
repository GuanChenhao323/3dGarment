"""Score frozen bivariate count predictions. Reference totals enter only here."""

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_ordered_instructions import annotated, match, rings
from audit_realized_graphs import named
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import command_total_plans as gen

p = gen.parent
old = p.old
store = p.store
STUDY = "command_total_grade"
HISTORY = "cded370bc7968e379062b125f56315a72ceda6555f462291b5889532e03ffdd0"
ARMS = ("emitted", "mode", "type", "totals", "given")
PAIRS = (
    ("totals", "type"),
    ("type", "emitted"),
    ("totals", "emitted"),
    ("emitted", "mode"),
    ("given", "type"),
    ("given", "emitted"),
)
METRICS = ("counts", "kind", "donor", "full", "exact_kind", "exact_donor", "exact_full")


def counts(kinds):
    x = Counter(kinds)
    return x["gather"], x["ease"]


def judge(plan, commands, target, desired, structure):
    if commands is None:
        return {m: 0 for m in METRICS}
    n = counts(op[0] if op else "seam_equal" for op in commands)
    data = annotated(named(plan), ops=commands)
    reached = {}
    for mode in ("exact", "sewn"):
        k = match(rings(data, mode == "sewn"), target[mode]) if structure[mode] else 0
        if bool(k) != bool(structure[mode]) or (k >= 2 and n != desired):
            raise ValueError("Structure or counts changed")
        reached[mode] = k
    if reached["exact"] > reached["sewn"]:
        raise ValueError("Inverted order")
    return {
        "counts": int(bool(reached["sewn"]) and n == desired),
        **{
            prefix + k: int(reached[mode] >= j)
            for mode, prefix in (("sewn", ""), ("exact", "exact_"))
            for j, k in enumerate(("kind", "donor", "full"), 2)
        },
    }


def evaluate(items, sig, ref, reader):
    row, base, order, history, grade = items
    key = p.pred.STUDY
    if (
        any(r["input"][key] != sig[key] for r in (row, order, history, grade))
        or history["input"][p.prior.STUDY] != sig[p.prior.STUDY]
    ):
        raise ValueError("Misaligned prediction")
    plan = base["plans"]["joint"]
    v = reader.infer(plan, row["logits"])
    if any(row[k] != v[k] for k in v):
        raise ValueError("Replayed choices differ")
    menus = reader.options(plan, row["logits"])
    _, _, states = gen.paths(menus)
    truth = old.expected(*old.reference(ref))
    desired = counts(t[0] for t in truth.values())
    gt = annotated(old.old.structure(json.loads(ref["geometry_text"])), truth=truth)
    target = {k: rings(gt, k == "sewn") for k in ("exact", "sewn")}
    commands = {
        "emitted": plan["operations"],
        "mode": plan["mode"],
        "type": row["type"],
        "totals": row["totals"],
        "given": reader.expand(plan, menus, states[desired][2])
        if desired in states
        else None,
    }
    if counts(op[0] if op else "seam_equal" for op in commands["totals"]) != tuple(
        row["counts"]
    ):
        raise ValueError("Wrong totals")
    orig = order["outputs"]["joint"]
    results = {
        k: judge(plan, c, target, desired, orig["operations"])
        for k, c in commands.items()
    }
    for arm, reader_key in (("emitted", "operations"), ("mode", "mode")):
        for mode, prefix in (("exact", "exact_"), ("sewn", "")):
            if any(
                results[arm][prefix + k] != int(orig[reader_key][mode] >= j)
                for j, k in enumerate(("kind", "donor", "full"), 2)
            ):
                raise ValueError("Baseline order drift")
    for z in results.values():
        if any(
            z[k] > int(history["levels"][1] >= j)
            for j, k in enumerate(("kind", "donor", "full"), 2)
        ):
            raise ValueError("Exceeded count-free menu ceiling")
    return {
        "group": grade["group"],
        **{g: history[g] for g in ("novel", "unseen", "new", "common")},
        "signed": int(bool(orig["operations"]["sewn"])),
        "exact": int(bool(orig["operations"]["exact"])),
        "infeasible": int(commands["given"] is None),
        "scores": results,
        "changed": {
            k: int(c is not None and c != commands["emitted"])
            for k, c in commands.items()
        },
    }


def decision(t):
    out = []
    for k in ("type", "totals"):
        z = t["all", k]
        e = t["all", "emitted"]
        passed = (
            z["kind"] >= e["kind"] + 5
            and z["donor"] >= e["donor"]
            and z["full"] >= e["full"]
            and t["novel", k]["kind"] >= t["novel", "emitted"]["kind"]
        )
        out.append({"arm": k, "advance": int(passed)})
    return out


def tables(rows):
    t = {}
    pairs = []
    for g, n in p.GROUPS.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Cohort mismatch")
        for k in ARMS:
            t[g, k] = {
                "group": g,
                "arm": k,
                "n": n,
                "signed": sum(r["signed"] for r in seq),
                "exact": sum(r["exact"] for r in seq),
                "changed": sum(r["changed"][k] for r in seq),
                "unavailable": sum(r["infeasible"] for r in seq) if k == "given" else 0,
                **{m: sum(r["scores"][k][m] for r in seq) for m in METRICS},
            }
        for a, b in PAIRS:
            diff = [
                [r["scores"][a][k] - r["scores"][b][k] for k in METRICS] for r in seq
            ]
            pairs.extend(
                {"group": g, "arm": a, "control": b, **d}
                for d in p.prior.a.control.intervals(seq, METRICS, diff)
            )
    return {
        "command_total_scores.csv": list(t.values()),
        "command_total_pairs.csv": pairs,
        "command_total_gate.csv": decision(t),
    }


def run(root, paired, refs, archive, full, published):
    cfg, bank = p.check(root, paired, refs)
    reader = gen.Reader(bank)
    meta = read(root / gen.STUDY / "protocol.json")
    if (
        meta["code"] != digest(Path(gen.__file__))
        or cfg["paired"] != meta["paired"]
        or meta["spec"] != digest(gen.SPEC)
    ):
        raise ValueError("Source drift")
    tag = {
        "code": digest(Path(__file__)),
        "spec": meta["spec"],
        "refs": cfg["refs"],
        "paired": cfg["paired"],
        "archives": {
            gen.STUDY: archive,
            p.pred.STUDY: p.PLANS,
            p.prior.STUDY: p.ORDER,
            p.STUDY: HISTORY,
            p.prior.a.STUDY: p.prior.FIRST,
        },
        "modules": [digest(Path(x.__file__)) for x in (p, p.prior, old, store, gen)],
        "helpers": signature(
            (
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "score_stitch_program",
                "score_rule_recovery",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = old.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1], reader),
        tables,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        parser.add_argument(k, type=Path)
    parser.add_argument("archive")
    for k in ("full", "published"):
        parser.add_argument("--" + k, action="store_true")
    run(**vars(parser.parse_args()))
