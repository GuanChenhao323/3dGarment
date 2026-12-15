"""Separate missing direction, wrong cap and solver limits with privileged substitutions."""

import argparse
from pathlib import Path

from activate_draft_ease import execute
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from paired_controls import references
from predict_stitch_program import digest, record_json
from score_activated_ease import check_case, load_case, measure, sources
from score_stitch_program import reference
from seam_fragments import signature
from select_by_draft import predictions

MODES = ("mixed", "amount", "target", "matched")


def replace(ops, j, truth, mode):
    if mode not in MODES:
        raise ValueError("Unknown diagnostic")
    target = ops[j]
    ref = truth[pair(*target[1:3])]
    if ref[0] != "ease":
        raise ValueError("Need reference ease")
    out = ops.copy()
    correct = target[0] == "ease" and tuple(target[1]) == tuple(ref[1])
    if mode == "amount" and correct:
        out[j] = [*target[:3], ref[3]]
    elif mode == "target":
        out[j] = ref
    elif mode == "matched":
        out = [truth.get(pair(*op[1:3]), op) for op in ops]
    return out


def diagnose(src, old):
    p, programs, j, truth, k, count = src
    results = {}
    details = {}
    for m in MODES:
        ops = replace(programs["mixed"], j, truth, m)
        rules = dict.fromkeys(programs, ops)
        edit = {"steps": execute(p, rules, j)}
        scores, tags = measure((p, rules, j, truth, k, count), edit, "none")
        row = scores["mixed"]
        if "outside" not in tags or (m == "mixed" and row != old["results"]["mixed"]):
            raise ValueError("Edit replay changed")
        if m in ("target", "matched") and row["own"] != row["reached"]:
            raise ValueError("Incorrect target")
        results[m] = row
        details[m] = edit["steps"]["mixed"]
    return results, details


def tables(rows):
    data = []
    for tag in ("all", "complete", "incomplete"):
        g = [
            r["results"]
            for r in rows
            if tag == "all"
            or r["results"]["mixed"]["complete"] == int(tag == "complete")
        ]
        if not g:
            continue
        for i, m in enumerate(MODES):
            vals = {f: sum(t[m][f] for t in g) for f in g[0][m]}
            ctrl = MODES[max(0, i - 1)]
            gain = sum(t[m]["reached"] > t[ctrl]["reached"] for t in g)
            loss = sum(t[m]["reached"] < t[ctrl]["reached"] for t in g)
            data.append(
                dict(
                    support=tag,
                    method=m,
                    n=len(g),
                    control=ctrl,
                    gain=gain,
                    loss=loss,
                    **vals,
                )
            )
    return {"scores.csv": data}


def run(validation, refs, lookup, head, first):
    out = head / "limit_diagnosis"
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
            "grade": digest(head / "edit_grade/all/done.json"),
            "indices": list(sel),
            "helpers": signature(
                (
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
    pilot = None if first else inputs(out, "first", "diagnose_ease_limits")[1]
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
        result, details = diagnose(src, sel[i])
        obj = {
            "rank": i,
            "source": h,
            "input": gf[name],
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
