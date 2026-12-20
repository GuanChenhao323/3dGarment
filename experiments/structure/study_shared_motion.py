"""Reconstruct the frozen panel choices, audit exclusions, and look for legal motion."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from direct_gather_mode import finish
from guard_cut_geometry import failures
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import displacement
from score_stitch_program import parse_output
from seam_fragments import signature
from seam_reach import impossible
from shared_endpoint_bound import worst
from solve_local_seam_graph import residual, solve_local

from experiments.structure import evaluate_walk as base
from experiments.structure import library_motion as motion
from experiments.structure import panel_compatibility as comp
from experiments.structure import panel_library as bank
from experiments.structure import shared_motion as sh
from experiments.structure.audit_library_motion import MOVE
from experiments.structure.augment_sewn import archive
from sewable.gen.stitch_program import compact, expand

SPEC = Path("docs/panel-shared-motion.md")
GAP = "ce27954f9009759576164d39572ccb4a96d405a34bd94ee1fa62075cd0744bd6"
NEW = ("shared", "single", "unattributed", "witness", "open")
SEEDS = ("initial", "local")
MODES = ("start", "extended")


def outline(obj, chosen, r, library):
    if chosen is None:
        return parse_output(compact(obj), "geometry")[0]
    panels = []
    for p, v in zip(obj["panels"], r["picks"], strict=True):
        j = chosen[p["name"]]
        if not 0 <= j <= max(1, len(v["ids"])):
            raise ValueError("Invalid selection")
        if not v["ids"] or j == len(v["ids"]):
            panels.append(p)
        else:
            i, k, u = v["ids"][j]
            panels.append(bank.graft(p, ((i, k, u), library[i, k])))
    return parse_output(compact({**obj, "panels": panels}), "geometry")[0]


def validate(p, q, ops, target, old):
    before = np.array([residual(p, t) for t in ops])
    after = np.array([residual(q, t) for t in ops])
    independent = np.array([residual(q, t) for t in target])
    vals = {
        "initial": int(before.max() <= 3),
        "solved": int(after.max() <= 3),
        "before": int(sum(before > 3)),
        "after": int(sum(after > 3)),
        "repair": int(sum((before > 3) & (after <= 3))),
        "harm": int(sum((before <= 3) & (after > 3))),
        "independent": int(independent.max() <= 3),
        "independent_bad": int(sum(independent > 3)),
        "cut": int(bool(failures(q))),
        "initial_cut": int(bool(failures(p))),
    }
    if any(old[k] != v for k, v in vals.items()) or any(
        abs(old[k] - v) > 1e-7
        for k, v in (
            ("motion", displacement(p, q)),
            ("peak", after.max()),
            ("declared_peak", independent.max()),
        )
    ):
        raise ValueError("Archived solve drift")


def record(p, q, ops, target):
    if q is None or worst(q, ops) > 3:
        return None
    moves = json.loads(compact(sh.serialize(p, q)))
    v = sh.replay(p, moves)
    if not sh.valid(p, v) or displacement(p, v) > 10.000001 or worst(v, ops) > 3:
        raise ValueError("Bad nonlinear witness")
    return {
        "moves": moves,
        "clean": int(not failures(v)),
        "peak": float(worst(v, ops)),
        "independent": int(worst(v, target) <= 3),
        "declared_peak": float(worst(v, target)),
        "motion": float(displacement(p, v)),
    }


def analyze(p, ops, target, old):
    q = solve_local(p, ops)
    validate(p, q, ops, target, old)
    if old["solved"]:
        return {"state": "archived"}
    blocked = impossible(p, ops)
    if blocked:
        return {"state": "interval", "indices": sorted(blocked)}
    proof = sh.checked_bound(p, ops)
    if proof["status"] == "joint":
        core = sh.conflict(p, ops, proof)
        return {"state": core["status"], "conflict": core, "bound": proof["bound"]}
    result = {"proof": proof, "mean": record(p, sh.witness(p, ops, proof), ops, target)}
    for label, seed in zip(SEEDS, (p, q), strict=True):
        sol, report = sh.refine(p, ops, seed)
        result[label] = {"report": report, "witness": record(p, sol, ops, target)}
    result["state"] = (
        "witness"
        if result["mean"] or any(result[m]["witness"] for m in SEEDS)
        else "open"
    )
    return result


def case(w, rec, prior, r, library, gap):
    obj = w["drawings"]["predicted"]["geometry"]
    target = expand(obj, w["rules"]["declared"])
    data = {}
    for arm in comp.ARMS:
        ops = expand(obj, w["rules"][arm])
        a = {}
        for mode in MODES:
            ids = prior["result"][arm][mode]["picks"] if mode == "extended" else None
            p = outline(obj, ids, r, library)
            a[mode] = analyze(p, ops, target, rec["result"][arm][mode])
        state = a["extended"]["state"]
        if (int(state in NEW), int(state == "archived"), int(state == "interval")) != (
            gap[arm]["remaining"],
            gap[arm]["attained"],
            gap[arm]["all_blocked"] + gap[arm]["chosen_blocked"],
        ):
            raise ValueError("Wrong unresolved partition")
        data[arm] = a
    return data


def summarize(sub):
    z = {k: sum(t["state"] == k for t in sub) for k in ("interval", "archived", *NEW)}
    z["remaining"] = sum(z[k] for k in NEW)
    if z["remaining"] + z["interval"] + z["archived"] != len(sub):
        raise ValueError("Incomplete accounting")
    active = [r for r in sub if r["state"] in ("witness", "open")]

    def step_hit(r):
        x = r["initial"]["report"]["first"]
        return bool(x and x["valid"] and x["peak"] <= 3)

    z["first_step"] = sum(map(step_hit, active))
    z["mean"] = sum(bool(t["mean"]) for t in active)
    z["from_initial"] = sum(bool(t["initial"]["witness"]) for t in active)
    z["from_local"] = sum(bool(t["local"]["witness"]) for t in active)
    z["errors"] = sum("error" in t[k]["report"] for t in active for k in SEEDS)
    found = [[t[k]["witness"] for k in SEEDS if t[k]["witness"]] for t in active]
    z["iterative"] = sum(bool(v) for v in found)
    z["iterative_clean"] = sum(any(x["clean"] for x in v) for v in found)
    z["iterative_declared"] = sum(any(x["independent"] for x in v) for v in found)
    z["new_clean"] = sum(
        any(x and x["clean"] for x in [t["mean"], *v])
        for t, v in zip(active, found, strict=True)
    )
    z["lower"] = z["archived"] + z["witness"]
    z["upper"] = z["lower"] + z["open"]
    return z


def tables(rows):
    counts = []
    cores = []
    gate = []
    for flag, s in [(True, "novel"), (False, "familiar")]:
        for arm in comp.ARMS:
            for mode in MODES:
                sub = [t["result"][arm][mode] for t in rows if t["novel"] == flag]
                if len(sub) != 42:
                    raise ValueError("Missing stratum")
                group = {"support": s, "arm": arm, "drawing": mode}
                z = summarize(sub)
                counts.append({**group, "n": len(sub), **z})
                conflicts = [x["conflict"] for x in sub if x["state"] == "shared"]
                cores.append(
                    {
                        **group,
                        "shared": len(conflicts),
                        "two": sum(len(x["ids"]) == 2 for x in conflicts),
                        "larger": sum(len(x["ids"]) > 2 for x in conflicts),
                        "some_passing": sum(x["initial_good"] > 0 for x in conflicts),
                        "max_size": max((len(x["ids"]) for x in conflicts), default=0),
                    }
                )
                if arm == "declared" and mode == "extended":
                    if z["remaining"] != (15 if flag else 12):
                        raise ValueError("Baseline cases changed")
                    if flag:
                        gate.append(
                            {
                                "allocate": int(z["shared"] >= 8),
                                "autonomous": int(z["iterative_clean"] >= 3),
                            }
                        )
    return {
        "sharedmove_counts.csv": counts,
        "sharedmove_cores.csv": cores,
        "sharedmove_gate.csv": gate,
    }


def run(root, paired, first, published):
    private(root)
    if first and published:
        raise ValueError("Full reports only")
    src = root / "panel_library"
    cases = archive(root, "panel_library", comp.SEAL)
    gap = archive(root, "panel_move_audit", GAP)
    prior = archive(root, "panel_compatibility", motion.ARCHIVE)
    solver = archive(root, "panel_move", MOVE)
    meta = read(src / "protocol.json")
    source = archive(root, "witness_closure", meta["sources"]["witness_closure"])
    pilot = read(src / "first/done.json")["files"]
    ix = pilot if first else read(src / "all/done.json")["files"]
    rows = [cases(int(k[5:-5])) for k in sorted(ix) if k.startswith("case_")]
    if digest(paired / "geometry.train.jsonl") != meta["training"] or len(rows) != (
        4 if first else 84
    ):
        raise ValueError("Changed cohort")
    need = set()
    for r in rows:
        i = r["rank"]
        a = prior(i)["result"]
        g = source(i)["drawings"]["predicted"]["geometry"]
        for p, v in zip(g["panels"], r["picks"], strict=True):
            for m in comp.ARMS:
                index = a[m]["extended"]["picks"][p["name"]]
                if index < len(v["ids"]):
                    need.add(tuple(v["ids"][index][:2]))
    library = {
        (i, j): p
        for i, _, g in base.rows(paired, "geometry", 0, 10000)
        for j, p in enumerate(g["panels"])
        if (i, j) in need
    }
    out = root / "shared_motion"
    part = "first" if first else "all"
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "source": [comp.SEAL, motion.ARCHIVE, MOVE, GAP],
        "lib": digest(Path(sh.__file__)),
        "protocol": digest(SPEC),
        "helpers": signature(
            (
                "shared_endpoint_bound",
                "shared_lengths",
                "seam_reach",
                "solve_local_seam_graph",
                "repair_rectangular_panels",
                "guard_cut_geometry",
                "score_coupled_images",
                "score_stitch_program",
            )
        ),
        "reach": digest(Path("scripts/seam_reach.py")),
    }
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    result = []
    saved = {}
    for r in rows:
        i = r["rank"]
        w = source(i)
        rec = case(w, solver(i), prior(i), r, library, gap(i))
        row = {
            "source": digest(out / "protocol.json"),
            "rank": i,
            "novel": r["novel"],
            "result": json.loads(compact(rec)),
        }
        result.append(row)
        f = out / f"case_{i:03d}.json"
        if published or not first and f.name in pilot:
            if row != read(f):
                raise ValueError("Changed result")
        else:
            record_json(f, row)
        saved[f.name] = digest(f)
        if len(result) % 10 == 0:
            print("records", len(result), flush=True)
    summary = {} if first else tables(result)
    if not published:
        finish(out, part, saved, summary)
    for k, v in summary.items():
        f = out / part / k
        if (
            render(v) != f.read_bytes()
            or published
            and f.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Summary drift")
        print(k, digest(f))
    print(part, digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
