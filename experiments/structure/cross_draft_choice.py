"""Bound the return to choosing between two whole seam commands per stitch."""

import argparse
import json
from pathlib import Path

from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure

from experiments.structure import cross_draft_fields as fields
from experiments.structure import evaluate_walk as base
from experiments.structure import order_command_distance as cost
from experiments.structure import sewn_addresses as core
from experiments.structure.study_merge_stars import index
from sewable.gen.stitch_program import compact

PRED = "f5d5a9bc99d339cfff025bae34d6e8f8d1a75fc23f3c352ff03615e35f4761fa"
GRADE = "73e3df46d63926de3b7cbae8c983d535bf3acaaee6dba0605c0ae2872e54b274"
SPEC = Path("docs/cross-draft-choice.md")
MODES = ("port", "rotated")


def compare(shape, commands, levels, target, m):
    # exact() labels its two generic input slots using names from the original study.
    variants = ("ordinal", m + "_whole")
    if (levels[variants[0]] > 0) != (levels[variants[1]] > 0):
        raise ValueError("Order drift")
    if not levels["ordinal"]:
        return {}
    parts = [core.rings(core.annotated(shape, ops=commands[k]), True) for k in variants]
    values = cost.exact(*parts, core.rings(target, True))
    result = {}
    for k, v in cost.LEVEL.items():
        a, b, c = [values[r][k] for r in cost.READERS]
        if any(
            (p["cost"] == 0) != (levels[key] >= v)
            for p, key in zip((a, b), variants, strict=True)
        ) or c["cost"] > min(a["cost"], b["cost"]):
            raise ValueError("Individual minimum inconsistent")
        # Verify the witness using one actual command per stitch on the chosen map.
        left, right = [core.annotated(shape, ops=commands[key])[1] for key in variants]
        mapping = {tuple(u): tuple(w) for u, w in c["map"]}
        bad = []
        take = []
        for u, (w, _, op) in sorted(left.items()):
            if u > w:
                continue
            t = target[1][mapping[u]][2]
            if core.quality(op, t) < v:
                if core.quality(right[u][2], t) >= v:
                    take.append(list(u))
                else:
                    bad.append(list(u))
        if bad != [list(x) for x in c["bad"]] or len(bad) != c["cost"]:
            raise ValueError("Infeasible witness")
        result[k] = {
            "base": a["cost"],
            "source": b["cost"],
            "either": min(a["cost"], b["cost"]),
            "switch": c["cost"],
            "witness": c,
            "replace": take,
        }
    return result


def stream(root, paired, refs, ids):
    old = root / "cross_draft_contact_v2/execute"
    bank = root / "cross_draft_fields/execute"
    scores = root / "cross_draft_fields/grade"
    plans = index(old, fields.PRED)
    pred = index(bank, PRED)
    marks = index(scores, GRADE)
    meta = read(scores / "protocol.json")
    if (
        meta["pred"] != PRED
        or meta["refs"] != digest(refs)
        or meta["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Input drift")
    truth = cohort(paired, refs)
    for i in ids:
        name = f"case_{i:03d}.json"
        g = checked(old, plans, i)["first"]["graph"]
        row = checked(bank, pred, i)
        s = checked(scores, marks, i)
        if row["input"] != plans[name] or s["input"] != pred[name]:
            raise ValueError("Unpaired predictions")
        ref = truth[i - 1]
        target = core.annotated(
            structure(json.loads(ref["geometry_text"])), truth=expected(*reference(ref))
        )
        levels = s["levels"]
        values = {
            m: compare(core.structure(g), row["commands"], levels, target, m)
            for m in MODES
        }
        if any(
            min(3, levels[m + "_whole"]) != min(3, levels[m + "_role"]) for m in MODES
        ):
            raise ValueError("Changed direction")
        yield {
            "rank": i,
            "input": marks[name],
            "seams": len(target[1]) // 2,
            "values": values,
            **{k: s[k] for k in ("unseen", "novel")},
        }


def tables(rows):
    counts = []
    gains = []
    results = {}
    for tag, n in SUPPORT.items():
        sub = [r for r in rows if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Denominator drift")
        for m in MODES:
            ok = [r for r in sub if r["values"][m]]
            values = [r["values"][m] for r in ok]
            for k in cost.LEVEL:
                t = {
                    "support": tag,
                    "method": m,
                    "metric": k,
                    "n": n,
                    "orders": len(ok),
                    "seams": sum(r["seams"] for r in ok),
                }
                for a in ("base", "source", "either", "switch"):
                    scores = [v[k][a] for v in values]
                    t[a] = scores.count(0)
                    t[a + "_errors"] = sum(scores)
                counts.append(t)
                results[tag, m, k] = t
            for event in ("gained", "lost"):
                cases = [
                    v
                    for v in values
                    if (bool(v["direction"]["base"]), bool(v["direction"]["source"]))
                    == ((True, False) if event == "gained" else (False, True))
                ]
                gains.append(
                    {
                        "support": tag,
                        "method": m,
                        "direction": event,
                        "n": len(cases),
                        "either_full": sum(v["full"]["either"] == 0 for v in cases),
                        "switch_full": sum(v["full"]["switch"] == 0 for v in cases),
                        "still_missing": sum(v["full"]["switch"] > 0 for v in cases),
                        "min_changes": sum(v["full"]["switch"] for v in cases),
                    }
                )
    p = results["all", "port", "full"]
    u = results["unseen", "port", "full"]
    yes = (
        p["switch"] >= p["either"] + 5
        and p["switch"] > results["all", "rotated", "full"]["switch"]
        and u["switch"] >= u["base"] + 2
    )
    return {
        "crosschoice_counts.csv": counts,
        "crosschoice_gains.csv": gains,
        "crosschoice_gate.csv": [{"train": int(yes)}],
    }


def run(root, paired, refs, first, published):
    private(root)
    if first and published:
        raise ValueError("Invalid mode")
    out = root / "cross_draft_choice"
    out.mkdir(parents=True, exist_ok=True)
    part = "first" if first else "all"
    ids = range(1, 9) if first else range(1, 501)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "pred": PRED,
        "grade": GRADE,
        "refs": digest(refs),
        "paired": digest(paired / "paired.json"),
        "implementation": [
            digest(Path(m.__file__)) for m in (base, core, cost, fields)
        ],
        "helpers": signature(
            (
                "score_coupled_images",
                "stitch_topology",
                "draw_port_stream",
                "audit_ordered_instructions",
                "score_rule_recovery",
                "score_stitch_program",
            )
        ),
    }
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol drift")
    if published:
        base.check(out, "all")
    source = digest(out / "protocol.json")
    rows = []
    saved = {}
    for j, r in zip(ids, stream(root, paired, refs, ids), strict=True):
        if j != r["rank"]:
            raise ValueError("Rank mismatch")
        path = out / f"case_{j:03d}.json"
        obj = json.loads(compact({**r, "source": source}))
        if j % 100 == 0:
            print(j, flush=True)
        if published or not first and j in range(1, 9):
            if read(path) != obj:
                raise ValueError("Case drift")
        else:
            record_json(path, obj)
        saved[path.name] = digest(path)
        rows.append(r)
    extra = tables(rows) if rows and not first else {}
    if not published:
        finish(out, part, saved, extra)
    for k, v in extra.items():
        f = out / part / k
        if (
            render(v) != f.read_bytes()
            or published
            and f.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Summary drift")
        print(k, digest(f))
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "paired", "refs"):
        p.add_argument(key, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
