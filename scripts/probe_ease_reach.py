"""Diagnose active edits without granting extra path length during relinearization."""

import argparse
from pathlib import Path

from activate_draft_ease import equation
from compare_vertex_transfer import inputs
from diagnose_ease_limits import replace
from direct_gather_mode import finish
from draw_port_stream import checked
from paired_controls import references
from predict_stitch_program import digest, record_json
from refine_seam_steps import minimum_gap, refine
from score_activated_ease import check_case, load_case, measure, sources
from score_coupled_images import displacement
from score_stitch_program import reference
from seam_fragments import signature
from select_by_draft import predictions


def probe(src, old):
    p, programs, j, truth, k, count = src
    results = {}
    details = {}
    for m in ("mixed", "target", "matched"):
        ops = replace(programs["mixed"], j, truth, m)
        rules = dict.fromkeys(programs, ops)
        spec = (p, rules, j, truth, k, count)
        ref = equation([truth[k]], 0)[0]
        lower = minimum_gap(p, ref)
        for policy in ("single", "repeat", "ring", "isolated"):
            trace = []
            step = old["steps"][m]
            if policy != "single" and ops[j][0] == "ease":
                actions = equation(ops, j)
                if policy == "isolated":
                    actions = [actions[j]]
                q, trace = refine(p, actions, ring=policy == "ring")
                motion = displacement(p, q)
                if motion > 10.00001:
                    raise ValueError("Budget exceeded")
                step = {
                    "status": "ok",
                    "vertices": {n: v.vertices.tolist() for n, v in q.panels.items()},
                    "motion": motion,
                }
            # Only the mixed column is used. 'repeat' is a non-edit control.
            edit = {"steps": dict.fromkeys((*rules, "repeat"), step)}
            edit["steps"]["repeat"] = {
                "status": "ok",
                "motion": 0,
                "vertices": {n: v.vertices.tolist() for n, v in p.panels.items()},
            }
            scores, tags = measure(spec, edit, "none")
            row = scores["mixed"]
            b = old["results"][m]
            if "outside" not in tags or (policy == "single" and row != b):
                raise ValueError("Mismatched control")
            if row["reached"] and lower > 3.00001:
                raise ValueError("Inconsistent interval")
            key = m + "_" + policy
            results[key] = dict(
                **row,
                excluded=int(lower > 3.00001),
                gain=int(row["reached"] > b["reached"]),
                loss=int(row["reached"] < b["reached"]),
                whole_gain=int(row["whole"] > b["whole"]),
                whole_loss=int(row["whole"] < b["whole"]),
                multi=int(len(trace) > 1),
            )
            details[key] = {"step": step, "trace": trace, "lower": lower}
    return results, details


def tables(rows):
    data = []
    for key in rows[0]["results"]:
        g = [r["results"][key] for r in rows]
        data.append(
            dict(
                support="all",
                method=key,
                n=len(g),
                **{k: sum(t[k] for t in g) for k in g[0]},
            )
        )
    return {"scores.csv": data}


def run(validation, refs, lookup, head, first):
    out = head / "ease_reach"
    base = head / "limit_diagnosis"
    meta, oldfiles = inputs(base, "all", "diagnose_ease_limits")
    if meta["grade"] != digest(head / "edit_grade/all/done.json"):
        raise ValueError("Different grade")
    if not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Home only")
    proof, files = sources(head, lookup, refs)
    gm, gf = inputs(head / "edit_grade", "all", "score_activated_ease")
    if gm["inputs"] != proof:
        raise ValueError("Source drift")
    sel = {
        i: o
        for i in range(113, 501)
        if "outside" in (o := checked(head / "edit_grade", gf, i))["tags"]
    }
    if len(sel) != 16:
        raise ValueError("Study changed")
    data, text = predictions(validation)
    chosen = list(sel)[: 2 if first else len(sel)]
    cases = [data["cases"][i - 1] for i in chosen]
    truth = references(cases, "val", refs)
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "grade": digest(base / "all/done.json"),
            "indices": list(sel),
            "helpers": signature(
                (
                    "refine_seam_steps",
                    "diagnose_ease_limits",
                    "score_activated_ease",
                    "activate_draft_ease",
                    "paired_controls",
                    "score_stitch_program",
                    "select_by_draft",
                    "solve_local_seam_graph",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "probe_ease_reach")[1]
    rows = []
    saved = {}
    for pos, case in enumerate(cases):
        i = case["rank"]
        name = f"case_{i:03d}.json"
        x = load_case(files, i)
        ref = reference(truth[case["garment_id"]])
        src = check_case(
            text["geometry"][i - 1], x["project"], x["edit"], ref, x["old"]
        )
        old = checked(base, oldfiles, i)
        if (
            old["input"] != gf[name]
            or old["results"]["mixed"] != sel[i]["results"]["mixed"]
        ):
            raise ValueError("Baseline drift")
        result, details = probe(src, old)
        obj = {
            "rank": i,
            "source": h,
            "input": oldfiles[name],
            "results": result,
            "steps": details,
        }
        if pilot and pos < 2 and checked(out, pilot, i) != obj:
            raise ValueError("Pilot drift")
        record_json(out / name, obj)
        rows.append(obj)
        saved[name] = digest(out / name)
    finish(out, "first" if first else "all", saved, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "refs", "lookup", "head"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
