"""Edit the first predicted gather on every eligible stable image result and round-trip DXF."""

import argparse
import json
from pathlib import Path

from generate_coupled_panels import programs
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from rematch_coupled_images import restore
from score_coupled_images import displacement
from score_given_incidence import bad, key
from solve_local_seam_graph import residual, solve_local
from summarize_visual_archive import rows
from summarize_visual_mates import write
from trace_generated_assembly import export, graph_for

from sewable.core.constraints import GATHER_MIN
from sewable.gen.stitch_program import compact

METHOD = "visual_program"
ARMS = ("unchanged", "predicted", "measured")
COUNTS = ["valid", "failed", "below_floor", "correct_side", "already", "target_ok", "others_harmed", "t1_fail", "pass_all", "rescued", "lost", "moved", "dxf_pass", "dxf_error"]


def choose(shape, rules):
    selected = [
        r
        for r in rows(shape / "scores.csv")
        if r["mode"] == "coupled" and r["method"] == METHOD
    ]
    if [int(r["rank"]) for r in selected] != list(range(1, 501)) or len(rules) != 500:
        raise ValueError("Incomplete image cohort")
    eligible = []
    for i, (r, p) in enumerate(zip(selected, rules, strict=True), 1):
        if p["rank"] != i:
            raise ValueError("Changed order")
        if int(r["stable_cut"]) and any(
            isinstance(x, list) and x[0] == "gather" for x in p[METHOD]
        ):
            eligible.append(i)
    if len(eligible) != 18 or sum(int(r["stable_cut"]) for r in selected) != 74:
        raise ValueError("Unexpected eligible cohort")
    return eligible


def requests(p, ops):
    j = next(i for i, op in enumerate(ops) if op[0] == "gather")
    op = ops[j]
    a, b = (p.edge(tuple(k)).length() for k in op[1:3])
    proposals = {"unchanged": ops}
    for m, ratio in (("predicted", op[3]), ("measured", a / b)):
        v = ratio * 1.05
        changed = list(ops)
        changed[j] = [*op[:3], v]
        proposals[m] = changed if v >= 1 + GATHER_MIN else None
    return j, proposals


def evaluate(p, q, op, truth):
    by_key = {key(x): x for x in truth}
    ref = by_key[key(op)]
    correct = ref[0] == "gather" and tuple(ref[1]) == tuple(op[1])
    target = [*ref[:3], ref[3] * 1.05] if correct else None
    before = residual(p, target) if correct else None
    after = residual(q, target) if correct else None
    harmed = [
        k
        for k, t in enumerate(truth)
        if (not correct or key(t) != key(op)) and residual(q, t) > 3
    ]
    t1 = bool(failures(q))
    ok = correct and after <= 3
    all_ok = ok and not harmed and not t1
    move = displacement(p, q)
    if move > 10.00001:
        raise ValueError("Unexpected large motion")
    return {
        "correct_side": int(correct),
        "already": int(correct and before <= 3),
        "target_ok": int(ok),
        "others_harmed": int(bool(harmed)),
        "t1_fail": int(t1),
        "pass_all": int(all_ok),
        "rescued": int(all_ok and before > 3),
        "lost": int(correct and before <= 3 and not all_ok),
        "moved": int(move > 1e-7),
    }, {"before_mm": before, "after_mm": after, "motion_mm": move, "harmed": harmed}


def run(rules, panels, score, shape, out, pilot):
    if (
        digest(rules / "rules.json") != read(rules / "protocol.json")["rules"]
        or digest(rules / "protocol.json") != read(panels / "protocol.json")["rules"]
        or digest(panels / "protocol.json") != read(score / "protocol.json")["panels"]
        or digest(score / "protocol.json") != read(shape / "protocol.json")["score"]
    ):
        raise ValueError("Wrong source")
    proposals = read(rules / "rules.json")
    ranks = choose(shape, proposals)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "shape": digest(shape / "scores.csv"),
            "config": digest(shape / "protocol.json"),
            "ranks": ranks,
            "xpbd": [ranks[0], ranks[-1]],
            "ratio": 1.05,
            "scripts": {
                k: digest(Path(__file__).with_name(k + ".py"))
                for k in (
                    "trace_generated_assembly",
                    "solve_local_seam_graph",
                    "rematch_coupled_images",
                )
            },
        },
    )
    table = []
    for i in ranks[:2] if pilot else ranks:
        name = f"case_{i:03d}.json"
        parent = read(shape / name)
        if parent["hashes"][1:] != [digest(panels / name), digest(score / name)]:
            raise ValueError("Changed saved coordinates")
        oracle = parent["trace"]["coupled_" + METHOD]["oracle"]
        g = read(panels / name)["variants"][METHOD]["geometry"]
        p = restore(g, read(score / name)["trace"][METHOD], oracle)
        ops = programs(g, proposals[i - 1])[METHOD]
        if (
            bad(p, oracle)
            or failures(p)
            or [key(x) for x in ops] != [key(x) for x in oracle]
        ):
            raise ValueError("Not a stable design")
        j, plans = requests(p, ops)
        for arm in ARMS:
            folder = out / f"{i:03d}_{arm}"
            path = folder / "result.json"
            if not path.exists():
                folder.mkdir(exist_ok=True)
                plan = plans[arm]
                row = {"rank": i, "method": arm, **dict.fromkeys(COUNTS, 0)}
                result = {
                    "source": digest(shape / name),
                    "target": j,
                    "ops": plan,
                    "row": row,
                }
                if plan is None:
                    row["below_floor"] = 1
                else:
                    try:
                        q = solve_local(p, plan) if arm != "unchanged" else p
                    except (ValueError, RuntimeError, ArithmeticError) as e:
                        row["failed"] = 1
                        result["error"] = str(e)
                    else:
                        metrics, details = evaluate(p, q, ops[j], oracle)
                        row.update(valid=1, **metrics)
                        result.update(details=details, pattern=q.to_json())
                        try:
                            dxf = export(q, graph_for(q, plan), folder / "pattern.dxf")
                            row["dxf_pass"] = int(dxf["pass"])
                            result["dxf"] = dxf
                        except (ValueError, RuntimeError, ArithmeticError) as e:
                            row["dxf_error"] = 1
                            result["dxf_error"] = str(e)
                record_json(path, json.loads(compact(result)))
            saved = read(path)
            if (
                saved["source"] != digest(shape / name)
                or saved["row"]["rank"] != i
                or saved["row"]["method"] != arm
                or (
                    "dxf" in saved
                    and saved["dxf"]["sha256"] != digest(folder / "pattern.dxf")
                )
            ):
                raise ValueError("Changed export")
            table.append(saved["row"])
        print(len(table), flush=True)
    totals = [
        {
            "method": m,
            "n": len(table) // 3,
            **{k: sum(r[k] for r in table if r["method"] == m) for k in COUNTS},
        }
        for m in ARMS
    ]
    write(out / ("pilot.csv" if pilot else "summary.csv"), totals)
    print("complete", len(table))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("rules", "panels", "score", "shape", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
