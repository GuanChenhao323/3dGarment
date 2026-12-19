"""Score count-compatible alternatives and attribute the upper bound to graph or geometry."""

import argparse
import json
from pathlib import Path

import torch
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_four_free import SOURCES as OLD
from draw_four_free import block, existing, fetch, sources, validate
from draw_port_stream import checked
from grade_conditional_links import tally
from grade_curve_assignment import score
from grade_stitch_vertex import sealed
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact

SOURCES = {
    **OLD,
    "material_grade": "grade_material_choice",
    "four_free_draw": "draw_four_free",
}
POLICIES = ("joint", "declared", "measured", "equal", "shift")
TOPO = ("stitches", "both", "incidence", "oriented", "exact")
TEST = ("complete", "length", "cut", "verified", "full_rule", "joint", "exact_joint")
SUPPORT = {"all": 500, "unseen": 111, "novel": 42, "opportunity": 59}


def endpoints(top, z):
    out = {k: top[k] for k in TOPO}
    if z is None:
        if top["stitches"]:
            raise ValueError("Skipped eligible path")
        return {**out, **dict.fromkeys(TEST, 0)}
    if any(z[k] != top[k] for k in ("incidence", "oriented", "exact")):
        raise ValueError("Changed graph grade")
    full = z["complete"]
    length = int(full and z["over"] == 0)
    cut = int(length and not z["t1_fail"])
    if not (
        z["exact_joint"]
        <= z["joint"]
        <= z["verified"]
        <= cut
        <= length
        <= full
        <= top["stitches"]
        and z["joint"] <= z["full_rule"] <= full <= z["valid"]
    ):
        raise ValueError("Endpoint order")
    return {**out, **{k: z[k] for k in TEST if k in z}, "length": length, "cut": cut}


def evaluate(src, sig, ref, i, stored=None):
    b = src["four_free_draw"]
    grade = src["edge_budget_grade"]
    prev = src["material_grade"]
    plans = src["edge_budget_plans"]["candidates"]
    if b["input"] != {k: sig[k] for k in OLD} or prev["input"]["draw"] != sig["draw"]:
        raise ValueError("Unpaired sources")
    cache = existing(src)
    target = structure(json.loads(ref["geometry_text"]))
    key = contour_key(*target)
    truth = reference(ref)
    ops = expected(*truth)
    fresh = {}
    rows = []
    for j, (plan, top, k) in enumerate(
        zip(plans, grade["candidates"], b["owners"], strict=True)
    ):
        t = plan["actions"]
        y = tally(plan, target, plans[0]["actions"])
        if any(top[f] != y[f] for f in top):
            raise ValueError("Wrong count or graph")
        if j and not top["stitches"]:
            if k is not None:
                raise ValueError("Expected count exclusion")
            rows.append(endpoints(top, None))
            continue
        if k != cache.get(compact(t), str(j)):
            raise ValueError("Changed proposal")
        data = b["entries"][k] if k == str(j) else block(src["draw"]["drawings"][k])
        validate(data, t)
        if j == 0 and i not in PILOT:
            z = prev["scores"]["free"]
        else:
            if stored is None:
                z, raw, proof = score(
                    data["entries"]["separate"], data["free"], ref, key, truth, ops, top
                )
                fresh[str(j)] = {"score": z, "raw": raw, "proof": proof}
            else:
                fresh[str(j)] = stored["fresh"][str(j)]
                z = fresh[str(j)]["score"]
            if not j and (
                z != prev["scores"]["free"]
                or fresh[str(j)]["raw"] != prev["raw"]["free"]
            ):
                raise ValueError("Changed Free outcome")
        rows.append(endpoints(top, z))
    if set(b["entries"]) != {str(j) for j, k in enumerate(b["owners"]) if k == str(j)}:
        raise ValueError("Orphan entry")
    return {
        "paths": rows,
        "fresh": fresh,
        "pick": {k: grade["pick"][k] for k in POLICIES},
        "unseen": grade["unseen"],
        "novel": grade["novel"],
        "opportunity": bool(
            not rows[0]["incidence"] and any(p["incidence"] for p in rows)
        ),
    }


def best(paths):
    return {k: max(p[k] for p in paths) for k in (*TOPO, *TEST)}


def tables(rows, first):
    scores, changes, paths, causes = [], [], [], []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Support change")
        if not g:
            continue
        base = [r["paths"][0] for r in g]

        def save(m, values, tag=tag, g=g, base=base):
            info = {"support": tag, "method": m, "n": len(g)}
            scores.append({**info, **{k: sum(x[k] for x in values) for k in base[0]}})
            for key in ("incidence", "complete", "verified", "joint"):
                gain = sum(x[key] > y[key] for x, y in zip(values, base, strict=True))
                loss = sum(x[key] < y[key] for x, y in zip(values, base, strict=True))
                changes.append({**info, "metric": key, "gain": gain, "loss": loss})

        for m in POLICIES:
            save(m, [r["paths"][r["pick"][m]] for r in g])
        for j in range(4):
            values = [r["paths"][j] for r in g]
            save("rank" + str(j + 1), values)
            if j:
                save("best" + str(j + 1), [best(r["paths"][: j + 1]) for r in g])
        records = [(r, j, x) for r in g for j, x in enumerate(r["paths"])]
        for select in ("all", "alternative", "correct", "correct_alt", "exact_alt"):
            sub = [
                (r, j, x)
                for r, j, x in records
                if select == "all"
                or (select == "alternative" and j)
                or (select == "correct" and x["incidence"])
                or (select == "correct_alt" and j and x["incidence"])
                or (select == "exact_alt" and j and x["exact"])
            ]
            eligible = [
                r["fresh"][str(j)]["score"] for r, j, x in sub if j and x["stitches"]
            ]
            paths.append(
                {
                    "support": tag,
                    "selection": select,
                    "paths": len(sub),
                    "designs": len({r["rank"] for r, _, _ in sub}),
                    **{k: sum(x[k] for _, _, x in sub) for k in base[0]},
                    "graded_alt": len(eligible),
                    **{
                        k: sum(x[k] for x in eligible)
                        for k in (
                            "generation_rejected",
                            "relation_rejected",
                            "solver_failed",
                            "valid",
                            "t1_fail",
                        )
                    },
                }
            )
        for cause in ("wrong", "incomplete", "complete", "verified"):
            sub = []
            for r in g:
                a = r["paths"][0]
                reason = (
                    "verified"
                    if a["verified"]
                    else "complete"
                    if a["complete"]
                    else "incomplete"
                    if a["incidence"]
                    else "wrong"
                )
                if reason == cause:
                    sub.append((a, best(r["paths"])))
            causes.append(
                {
                    "support": tag,
                    "baseline": cause,
                    "n": len(sub),
                    **{
                        k + "_gain": sum(y[k] > x[k] for x, y in sub)
                        for k in (
                            "incidence",
                            "complete",
                            "verified",
                            "joint",
                            "full_rule",
                            "exact_joint",
                        )
                    },
                }
            )
    return {
        "fourfree_scores.csv": scores,
        "fourfree_pairs.csv": changes,
        "fourfree_paths.csv": paths,
        "fourfree_causes.csv": causes,
    }


def run(root, paired, refs, first, published, recompute):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta, files, origin = sources(root, SOURCES)
    h = digest(paired / "paired.json")
    prior = meta["material_grade"]
    new = meta["four_free_draw"]
    if not (
        prior["paired"] == h == new["paired"]
        and prior["refs"] == digest(refs) == meta["edge_budget_grade"]["refs"]
        and new["spec"] == digest(Path("docs/four-free-plans.md"))
        and new["origin"] == {k: origin[k] for k in OLD}
        and prior["origin"]["draw"] == origin["draw"]
    ):
        raise ValueError("Study inputs")
    info = {
        "code": digest(Path(__file__)),
        "paired": h,
        "refs": prior["refs"],
        "spec": new["spec"],
        "origin": origin,
        "modules": prior["modules"],
        "helpers": {
            **prior["helpers"],
            **new["helpers"],
            **signature(
                (*SOURCES.values(), "grade_conditional_links", "grade_curve_assignment")
            ),
        },
    }
    out = root / "four_free_grade"
    if published or recompute:
        old, archive = inputs(out, "all", "grade_four_free")
        if old != info:
            raise ValueError("Changed inputs")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", info)
    stamp = digest(out / "protocol.json")
    pilot = None if first else sealed(out, "first")
    truth = cohort(paired, refs)
    saved = {}
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        src, sig = fetch(root, files, i)
        stored = checked(out, archive, i) if published else None
        result = evaluate(src, sig, truth[i - 1], i, stored)
        row = json.loads(compact({"rank": i, "input": sig, "source": stamp, **result}))
        if pilot and i in PILOT and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        if published or recompute:
            if checked(out, archive, i) != row:
                raise ValueError("Replay drift")
        else:
            record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(
            {
                **row,
                "fresh": {j: {"score": r["score"]} for j, r in row["fresh"].items()},
            }
        )
        if i % 50 == 0:
            print("checked", i, flush=True)
    part = "first" if first else "all"
    reports = tables(rows, first)
    if not published and not recompute:
        finish(out, part, saved.copy(), reports)
    for name, data in reports.items():
        f = out / part / name
        if f.read_bytes() != render(data) or (
            (published or recompute)
            and f.read_bytes() != Path("reports", name).read_bytes()
        ):
            raise ValueError("Table drift")
        saved[part + "/" + name] = digest(f)
        print(name, digest(f))
    if saved != sealed(out, part):
        raise ValueError("Manifest drift")
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    for k in ("first", "published", "recompute"):
        mode.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
