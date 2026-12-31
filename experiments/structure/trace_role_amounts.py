"""Locate amount failures in revised or retained bundles on the original geometric map."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read
from score_rule_recovery import agreement, pair
from seam_fragments import signature

from experiments.structure import grade_draft_amounts as prev

store = prev.store
STUDY = "trace_role_amounts"
ARCHIVES = {
    **prev.ARCHIVES,
    prev.STUDY: "cecfebd53fe53f2038d9b05d0245bc319a1323dcd293813ec770b678fb8d5183",
}


def trace(items, sig, ref, s, bank, menus):
    h, d, v, hist, _, trial, grade = items
    if grade["input"] != {k: sig[k] for k in prev.ARCHIVES}:
        raise ValueError("Different samples")
    if not grade["gain"] or not grade["complete"]:
        return {"included": False}
    if not grade["directed"] or not grade["cap"]["context"]["geometric"]:
        raise ValueError("No available solution")
    p = {**h["plans"]["height"], "operations": v["commands"]["fused_graph"]}
    links = prev.audit.as_trace(hist["proof"][d["owners"]["height"]]["initial"])[
        "correspondence"
    ]
    truth = prev.audit.expected(*prev.audit.reference(ref))
    variable = {
        k[0]: opts for k, (_, opts) in prev.reader.variable(s, bank, menus, p).items()
    }

    def failed(i, op):
        a, b = links[i]["gt"]
        kind, donor, value, L = truth[pair(a, b)]
        if not op:
            if kind != "seam_equal":
                raise ValueError("Missing operation")
            return False
        side = int(tuple(a) != donor)
        z = agreement(
            kind, value, L, (op[0], (op[1], 0), (1 - op[1], 0), op[2]), (side, 0)
        )
        if not z.get("side"):
            raise ValueError("Role mismatch")
        return not z["three"]

    rows = []
    for idx, pos in prev.pred.role.positions(s, p).items():
        base = [p["operations"][i] for i in pos]
        options = variable.get(idx, [base])

        def bad(vec, pos=pos):
            return [op[0] for i, op in zip(pos, vec, strict=True) if failed(i, op)]

        ok = [j for j, x in enumerate(options) if not bad(x)]
        if not ok:
            raise ValueError("No intact option")
        wrong = bad(base)
        rows.append(
            {
                "idx": idx,
                "area": "revised" if idx in trial["changed"] else "retained",
                "ok": ok,
                "ease": wrong.count("ease"),
                "gather": wrong.count("gather"),
                "fail": {
                    k: int(bool(bad([c[i] for i in pos])))
                    for k, c in {"median": p["operations"], **trial["commands"]}.items()
                },
            }
        )
    for k, z in grade["scores"].items():
        if z["geometric"] != int(not any(r["fail"][k] for r in rows)):
            raise ValueError("Trace disagreement")
    if grade["cap"]["local"]["geometric"] != int(
        not any(r["fail"]["median"] for r in rows if r["area"] == "retained")
    ):
        raise ValueError("Scope drift")
    return {"included": True, "rows": rows}


def tables(rows):
    seq = [r["rows"] for r in rows if r["included"]]
    if len(seq) != 10:
        raise ValueError("Check stratum")
    result = []
    for k in prev.ARMS:
        counts = {
            "arm": k,
            "n": len(seq),
            "pass": 0,
            "both": 0,
            "only_revised": 0,
            "only_retained": 0,
        }
        for area in ("revised", "retained"):
            sub = [r for group in seq for r in group if r["area"] == area]
            for m in ("ease", "gather"):
                counts[area + "_median_" + m] = sum(r[m] for r in sub)
            counts[area + "_bundles"] = len(sub)
            counts[area + "_failed"] = sum(r["fail"][k] for r in sub)
            counts[area + "_fixed"] = sum(
                r["fail"]["median"] and not r["fail"][k] for r in sub
            )
            counts[area + "_harmed"] = sum(
                not r["fail"]["median"] and r["fail"][k] for r in sub
            )
        for group in seq:
            where = {r["area"] for r in group if r["fail"][k]}
            counts[
                (
                    "pass"
                    if not where
                    else "both"
                    if len(where) > 1
                    else "only_" + next(iter(where))
                )
            ] += 1
        result.append(counts)
    return {"draft_role_amounts_trace.csv": result}


def run(root, paired, refs, full, published):
    cfg = read(root / prev.STUDY / "protocol.json")
    old = read(root / prev.previous.STUDY / "protocol.json")
    path = root / "regional_fit/all/done.json"
    file = root / prev.reader.training.STUDY / "dictionary.json"
    if not (
        cfg["code"] == digest(Path(prev.__file__))
        and cfg["spec"] == digest(prev.pred.SPEC)
        and old["code"] == digest(Path(prev.previous.__file__))
        and old["refs"] == digest(refs)
        and cfg["paired"] == old["paired"] == digest(paired / "paired.json")
        and digest(path) == prev.reader.old.BANK
        and digest(file) == prev.reader.DICTIONARY
    ):
        raise ValueError("Input drift")
    m = read(path)
    s = prev.reader.old.pred.decoder(m)
    menus = read(file)["books"]["minimax"]
    pop = prev.previous.base.old.cohort(paired, refs)
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "archives": ARCHIVES,
        "paired": cfg["paired"],
        "refs": old["refs"],
        "dictionary": prev.reader.DICTIONARY,
        "bank": prev.reader.old.BANK,
        "modules": [
            digest(Path(mod.__file__))
            for mod in (prev.reader, prev.pred, store, prev, prev.previous)
        ],
        "helpers": signature(
            (
                "cluster_plan_rules",
                "grade_neutral_joint",
                "audit_ordered_instructions",
                "audit_ordered_bundles",
                "score_rule_recovery",
                "score_coupled_images",
            )
        ),
    }

    def process(i, items, sig):
        return trace(items, sig, pop[i - 1], s, m["bank"], menus)

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
