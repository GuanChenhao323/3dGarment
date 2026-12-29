"""Trace errors in supplied-layout decisions to the original stitching calls."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import harvest_roundtrip as trace
from compare_visible_repairs import pair
from predict_stitch_program import digest, read

from experiments.structure import call_vote as vote
from experiments.structure import gather_call_bound as source
from experiments.structure import grade_wide_source as wide

model = wide.model
store = wide.pred.store
STUDY = "call_type_errors"
SPEC = Path("docs/call-type-errors.md")
SCORES = "663a3b8aca0bb0cf3d25615dd505f5ab8c724374ec929d7e5fe14b6319c5823a"


def evaluate(i, previous, ref, folders, rows):
    if "greedy64" not in previous["forced"]:
        return {"tested": 0}
    result = previous["forced"]["greedy64"]
    p, g, hashes = trace.locate(ref, folders)
    seen = set()
    names = {k: trace._safe_name(k, seen) for k in p.panels}
    native = {}
    for s in p.stitches:
        c = g.seam_relation_for_stitch(s.a, s.b)
        a, b = [(names[c.args[k][0]], c.args[k][1]) for k in ("a", "b")]
        key = pair(a, b)
        if key in native:
            raise ValueError("Duplicate harvest address")
        native[key] = (a, c)
    obj = json.loads(ref["geometry_text"])
    required = model.reference_layout(obj)
    proof = result["proof"]
    selected = {
        k: rows[j - 1][k] for k, j in zip(sorted(required), proof["take"], strict=True)
    }
    plan = {
        "actions": model.compile_actions(selected),
        "slots": sorted(k[0] for k in selected if len(k) == 1),
    }
    decoded = model.named(plan)
    pred = model.annotated(decoded, ops=proof["operations"])
    marks = model.annotated(
        model.structure(obj), truth=model.expected(*model.reference(ref))
    )
    if (
        model.match(model.rings(pred, False), model.rings(marks, False), True, True)
        != proof["score"]
    ):
        raise ValueError("Recompiled layout drift")
    groups = defaultdict(list)
    check = []
    for j, (u, v, _) in enumerate(decoded[1]):
        a, c = native.pop(pair(u, v))
        q = marks[1][u][2]
        y = pred[1][u][2]
        if c.type != q[0] or (c.type != "seam_equal" and (a == u) != q[1]):
            raise ValueError("Mismatched declaration")
        check.append((q[0], y[0], model.quality(y, q)))
        call = c.meta.get("rule_seq")
        f = source.family(c.meta.get("lineage", {}).get("class", ""))
        groups[("single", j) if call is None else ("call", call)].append(
            {
                "truth": q[0],
                "pred": y[0],
                "pair": sorted((u[0], v[0])),
                "missing": call is None,
                "family": f,
                "edge": [u, v],
            }
        )
    if native or Counter(check) != Counter(map(tuple, result["seams"])):
        raise ValueError("Earlier operation outcomes changed")
    details = []
    for (key, num), seq in groups.items():
        if len({r["family"] for r in seq}) != 1:
            raise ValueError("Inconsistent origin")
        details.append(
            {
                "source": key,
                "index": num,
                "family": seq[0]["family"],
                "rows": seq,
                "counts": vote.analyze(seq),
            }
        )
    return {
        "tested": 1,
        "role": result["role"],
        "supported": previous["supported"],
        "hashes": hashes,
        "calls": details,
        "control": vote.simulate(list(groups.values()), i),
    }


def total(calls):
    return {k: sum(c["counts"][k] for c in calls) for k in calls[0]["counts"]}


def tables(rows):
    origins = []
    effects = []
    control = []
    for group, n, errors in (
        ("tested", 34, 178),
        ("role", 28, 134),
        ("supported", 24, 117),
    ):
        seq = [r for r in rows if r.get(group)]
        allcalls = [c for r in seq for c in r["calls"]]
        t = total(allcalls)
        if len(seq) != n or t["errors"] != errors:
            raise ValueError(("Earlier counts changed", group, n, t["errors"]))
        for f in ("all", *source.FAMILIES):
            part = [c for c in allcalls if f == "all" or c["family"] == f]
            if part:
                origins.append({"group": group, "family": f, **total(part)})
        parts = [total(r["calls"]) for r in seq]
        before = sum(v["errors"] == 0 for v in parts)
        after = sum(v["errors"] - v["gain"] + v["loss"] == 0 for v in parts)
        single = sum(v["wrong_calls"] == 1 for v in parts)
        stats = []
        for j in range(200):
            gains, losses = zip(*(r["control"][j] for r in seq), strict=True)
            count = sum(
                v["errors"] - a + b == 0
                for v, a, b in zip(parts, gains, losses, strict=True)
            )
            diff = sum(gains) - sum(losses)
            stats.append(diff)
            control.append(
                {
                    "group": group,
                    "rep": j + 1,
                    "gain": sum(gains),
                    "loss": sum(losses),
                    "net": diff,
                    "after": count,
                }
            )
        p95 = sorted(stats)[189]
        effects.append(
            {
                "group": group,
                "n": n,
                "before": before,
                "after": after,
                "one_call": single,
                "several": n - before - single,
                "net": t["gain"] - t["loss"],
                "p95": p95,
            }
        )
        if group == "role":
            gate = {
                "sibling": int(2 * t["sibling"] >= t["errors"]),
                "designs": int(after >= before + 3),
                "control": int(t["gain"] - t["loss"] > p95),
            }
    return {
        "call_type_origins.csv": origins,
        "call_type_effects.csv": effects,
        "call_type_control.csv": control,
        "call_type_decision.csv": [{**gate, "advance": int(all(gate.values()))}],
    }


def run(data, root, paired, refs, full, published):
    src = read(root / wide.STUDY / "protocol.json")
    stats = refs.parent / "sft.stats.json"
    folders = [Path(v).resolve().parent for v in read(stats)["cfg"]["gcd_index"]]
    if any(
        not d.is_relative_to(Path.home().resolve() / "sim_outputs") for d in folders
    ):
        raise ValueError("Home archive only")
    fit = root / "typed_fit/all/done.json"
    height = root / "height_fit/all/done.json"
    if (
        src["code"] != digest(Path(wide.__file__))
        or src["refs"] != digest(refs)
        or src["paired"] != digest(paired / "paired.json")
        or digest(fit) != wide.pred.ORIGINAL
        or digest(height) != wide.pred.ctrl.PARENT
    ):
        raise ValueError("Changed inputs")
    rows = model.training(
        data, paired, read(fit), src["paired"], read(height)["bands"]
    )[0]
    pop = store.old.cohort(paired, refs)
    tag = {
        "archives": {wide.STUDY: SCORES},
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "stats": digest(stats),
        "refs": src["refs"],
        "paired": src["paired"],
        "modules": [
            digest(Path(m.__file__)) for m in (model, trace, source, wide, vote)
        ],
    }

    def process(i, items, sig):
        return evaluate(i, items[0], pop[i - 1], folders, rows)

    if full:
        store.old.base.check(root / STUDY, "first")
    else:
        index = store.old.bind(root / wide.STUDY, SCORES)
        count = 0
        for i in range(1, 501):
            row = store.old.checked(root / wide.STUDY, index, i)
            if "greedy64" in row["forced"]:
                process(i, [row], None)
                count += 1
                if count == 4:
                    break
        if count != 4:
            raise ValueError("No pilot cases")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
