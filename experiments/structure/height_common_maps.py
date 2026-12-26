"""Privileged common-assignment study on sealed, independently generated Height outputs."""

import argparse
import json
from pathlib import Path

from compare_visible_repairs import pair
from free_boundary_lengths import restore
from predict_stitch_program import digest, read
from score_rule_recovery import agreement, expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual

from experiments.structure import draw_supervision as draw
from experiments.structure import grade_height_controls as control
from experiments.structure import paired_assignment as maps
from sewable.check.seamline import seam_line_residual
from sewable.gen.stitch_program import compact, expand

STUDY = "height_common_maps_v2"
SPEC = Path("docs/height-common-maps.md")
ARCHIVES = {
    "draw_height_programs": "b78431e620a1f460d239ab21b70d7a18a8ac986b700f94e964c993071b839fd9",
    "height_draw": "e4a19b6a382c77c54efde20bc9661718a384cc99b84e62bc4d29fe5a11145fab",
    "supervision_grade": "cfef3f9ae65dd3b602b6fee517e3cf5d144bfe69f475a27f4f7e3980690c4fde",
}
BINS = ("missing", "count", "graph", "possible")
READERS = ("predicted", "mode")
SUPPORT = {"all": 500, "unseen": 111, "novel": 42}


def mask(s, t, truth, ops, lengths):
    kind, donor, value, receiver = truth[pair(*t)]
    j = t.index(donor)
    a, b = s[j], s[1 - j]
    bits = 0
    for i, (table, final) in enumerate(zip(ops, lengths, strict=True)):
        if agreement(kind, value, receiver, table[s], a).get("three"):
            bits |= 1 << i
            if (
                final is not None
                and seam_line_residual(kind, final[a], final[b], value) <= 3
            ):
                bits |= 4 << i
    return bits


def replay(entry, plan):
    obj = entry["drawing"]["geometry"]
    if obj["stitches"] != plan["stitches"]:
        raise ValueError("Changed order")
    p = parse_output(compact(obj), "geometry")[0]
    links = [pair(a, b) for a, b, _ in obj["stitches"]]
    ops = []
    lengths = []
    states = {}
    for k, column in zip(READERS, ("operations", "mode"), strict=True):
        key = "height_" + k
        rules = entry["rules"][key]
        if rules != plan[column]:
            raise ValueError("Different rules")
        issued = expand(obj, rules)
        ops.append({pair(*op[1:3]): op for op in issued})
        sol = entry["solutions"][key]
        if sol["status"] != "ok":
            if sol["status"] not in ("relation_rejected", "solver_failed"):
                raise ValueError("Unknown status")
            states[k] = sol["status"]
            lengths.append(None)
            continue
        q = restore(p, **sol["step"])
        if any(residual(q, op) > 3 for op in issued):
            states[k] = "own_failure"
            lengths.append(None)
        else:
            states[k] = "ok"
            lengths.append({v: q.edge(v).length() for edge in links for v in edge})
    return links, ops, lengths, states, len(p.panels)


def evaluate(items, sig, ref):
    draft, source, history = items
    if (
        draft["input"]["height_draw"] != sig["height_draw"]
        or history["input"][1] != sig["height_draw"]
    ):
        raise ValueError("Different source")
    top = history["outputs"]["height"]
    plan = source["plans"]["height"]
    gt = reference(ref)
    truth = expected(*gt)
    if top != control.baseline.grade(
        plan, draw.old.structure(json.loads(ref["geometry_text"])), truth
    ):
        raise ValueError("Named comparison drift")
    owner = draft["owners"]["height"]
    entry = draft["entries"][owner] if owner is not None else None
    reason = "missing"
    certificate = {}
    states = {}
    isolated = {"src_isolated": 0, "dst_isolated": 0}
    if entry and entry["drawing"]["status"] == "ok":
        links, ops, lengths, states, n = replay(entry, plan)
        a = n - len(maps.incidence(links))
        b = len(gt[0].panels) - len(maps.incidence(truth))
        if min(a, b) < 0:
            raise ValueError("Overcounted panels")
        isolated = {"src_isolated": a, "dst_isolated": b}
        if not links or len(links) != len(truth):
            reason = "count"
        else:
            witnesses = maps.search(
                links, truth, lambda s, t: mask(s, t, truth, ops, lengths)
            )
            reason = "possible" if witnesses else "graph"
            if bool(witnesses and a == b) != bool(top["incidence"]):
                raise ValueError("Incidence discrepancy")
            certificate = {k: [w[s] for s in links] for k, w in witnesses.items()}
    named = top["named"]
    mode = top["mode_named"]
    if reason != "missing":
        if top["complete"] and reason != "possible":
            raise ValueError("Lost named witness")
        if named or mode:
            need = "both" if named and mode else "height_only" if named else "mode_only"
            if need not in certificate:
                raise ValueError("Lost named result")
    potential = {k: int(k in certificate) for k in maps.ASK}
    for k, other in (("height", "mode"), ("mode", "height")):
        if potential[k] != max(potential["both"], potential[k + "_only"]) or potential[
            k + "_length"
        ] != max(potential["both_length"], potential[k + "_length_only"]):
            raise ValueError("Inconsistent paired witnesses")
    if potential["length_and_advantage"] > min(
        potential["height_only"], potential["height_length_only"]
    ):
        raise ValueError("Lost exclusive witness")
    gain = named * (1 - mode)
    counts = {
        **isolated,
        **potential,
        "named_complete": top["complete"],
        "named_gain": gain,
        "named_loss": mode * (1 - named),
        "extra": (1 - gain) * potential["height_only"],
        "extra_length": (1 - gain) * potential["length_and_advantage"],
        "hits": top["hits"],
        "mode_hits": top["mode_hits"],
        "matched": top["match"],
        "height_self": int(states.get("predicted") == "ok"),
        "mode_self": int(states.get("mode") == "ok"),
    }
    return {
        **{k: history[k] for k in ("group", "unseen", "novel")},
        "reason": reason,
        "counts": counts,
        "states": states,
        "witnesses": certificate,
    }


def tables(rows):
    totals = []
    detail = []
    for name, n in SUPPORT.items():
        seq = [r for r in rows if name == "all" or r[name]]
        if len(seq) != n:
            raise ValueError("Changed support")

        def groups(subset):
            return len({compact(r["group"]) for r in subset})

        counts = {k: sum(r["counts"][k] for r in seq) for k in seq[0]["counts"]}
        totals.append(
            {
                "group": name,
                "n": n,
                "groups": groups(seq),
                **counts,
                **{
                    k + "_groups": groups([r for r in seq if r["counts"][k]])
                    for k in ("height_only", "extra", "extra_length", "named_gain")
                },
            }
        )
        for key in (*BINS[:-1], "unmatched_names", "complete_names"):

            def label(r):
                if r["reason"] != "possible":
                    return r["reason"]
                return (
                    "complete_names"
                    if r["counts"]["named_complete"]
                    else "unmatched_names"
                )

            block = [r for r in seq if label(r) == key]
            detail.append(
                {
                    "group": name,
                    "obstacle": key,
                    "n": len(block),
                    **{
                        k: sum(r["counts"][k] for r in block)
                        for k in (
                            "matched",
                            "hits",
                            "mode_hits",
                            "height",
                            "mode",
                            "height_only",
                            "extra_length",
                        )
                    },
                }
            )
    if totals[0]["groups"] != 325:
        raise ValueError("Different grouping")
    g = totals[0]["extra_length_groups"]
    return {
        "height_map_opportunities.csv": totals,
        "height_map_obstacles.csv": detail,
        "height_map_gate.csv": [{"groups": g, "check_geometry": int(g >= 4)}],
    }


def run(root, paired, refs, full, published):
    a, b, c = [read(root / k / "protocol.json") for k in ARCHIVES]
    if (
        any(x["paired"] != digest(paired / "paired.json") for x in (a, b, c))
        or c["refs"] != digest(refs)
        or c["archives"]["height_draw"] != a["archives"]["height_draw"]
        or a["archives"]["height_draw"] != ARCHIVES["height_draw"]
        or c["code"] != digest(Path(control.__file__))
    ):
        raise ValueError("Wrong inputs")
    tag = {
        "archives": ARCHIVES,
        "paired": c["paired"],
        "refs": c["refs"],
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "modules": [
            digest(Path(m.__file__))
            for m in (draw, maps, control, control.baseline, draw.old, draw.prior.model)
        ],
        "helpers": signature(
            (
                "program_relabeling",
                "resolve_program_symmetry",
                "score_rule_recovery",
                "free_boundary_lengths",
                "score_stitch_program",
                "repair_rectangular_panels",
                "grade_typed_links",
                "audit_sewn_order",
            )
        ),
    }
    if full:
        draw.old.base.check(root / STUDY, "first")
    cohort = draw.old.cohort(paired, refs)
    draw.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, cohort[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
