"""Audit a fixed numeric edit against independent construction labels and rematch the target."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from execute_message_edit import parent, replay
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from summarize_visual_mates import interval

from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact

STATUS = (
    "absent",
    "invalid",
    "rejected",
    "unmatched",
    "wrong_type",
    "wrong_side",
    "changed_parent",
    "stable",
)


def classify(link, op, truth, stitch):
    if link["source"] == "unmatched":
        return "unmatched", None
    if link["source"] != "gt_match":
        raise ValueError("Leaked label")
    ga, gb = link["gt"]
    kind, donor, value, length = truth[pair(ga, gb)]
    if kind != "gather":
        return "wrong_type", None
    direction = tuple(stitch.a if tuple(ga) == donor else stitch.b)
    if direction != tuple(op[1]):
        return "wrong_side", None
    correct = agreement(kind, value, length, op, direction)["three"]
    return "stable", {"correct": correct, "amount": value}


def mapping(p, truth):
    graph, info = intent_transfer(p, *truth)
    if info["n_declared"]:
        raise ValueError("Reference leak")
    return graph, info["per_stitch"]


def audit(d, e, v, ref):
    if v["status"] != "ok":
        return {"status": v["status"]}
    p, ops, j = parent(d, e)
    orig = parse_output(compact(d["drawings"]["program"]["geometry"]), "geometry")[0]
    truth = reference(ref)
    graph, links = mapping(orig, truth)
    if (
        pair(*ops[j][1:3]) != pair(orig.stitches[j].a, orig.stitches[j].b)
        or j != links[j]["stitch"]
    ):
        raise ValueError("Wrong order")
    status, meta = classify(links[j], ops[j], expected(*truth), orig.stitches[j])
    fields = {"status": status, "initial": links[j]}
    if not meta:
        return fields
    constraints = matched_ops(graph)
    t = next(
        k for k, op in enumerate(constraints) if pair(*op[1:3]) == pair(*ops[j][1:3])
    )
    old = constraints[t]
    if compact(old[:3]) != compact(ops[j][:3]) or old[3] != meta["amount"]:
        raise ValueError("Mismatched reference transfer")
    _, parent_links = mapping(p, truth)
    fields.update(meta, parent_link=parent_links[j])
    if parent_links[j] != links[j]:
        fields["status"] = "changed_parent"
        return fields
    target = [*old[:3], old[3] * 1.05]
    before = int(residual(p, old) <= 3)
    hold = int(residual(p, target) <= 3)
    complete = int(
        len(constraints) == len(p.stitches) == len(truth[0].stitches)
        and parent_links == links
    )
    prior = {k for k, op in enumerate(constraints) if residual(p, op) <= 3 and k != t}
    fields.update(
        before=before,
        hold=hold,
        fresh=before * (1 - hold),
        complete=complete,
        methods={},
    )
    for method in ("repeat", "edit"):
        q = replay(p, v["steps"][method])
        if q is None:
            fields["methods"][method] = {
                "failed": 1,
                "same": 0,
                "hit": 0,
                "full": 0,
                "harmed": 0,
            }
            continue
        _, post = mapping(q, truth)
        same = int(post[j] == links[j])
        okay = int(residual(q, target) <= 3)
        bad = {k for k, op in enumerate(constraints) if k != t and residual(q, op) > 3}
        full = int(
            complete
            and post == links
            and not bad
            and okay
            and not v["stats"][method]["cut_fail"]
        )
        fields["methods"][method] = {
            "failed": 0,
            "same": same,
            "hit": okay * same,
            "full": full,
            "harmed": len(prior & bad),
            "address": post[j],
            "error_um": round(1000 * residual(q, target)),
        }
    return fields


def tables(rows):
    counts = []
    effects = []
    for tag in ("all", "unseen", "new_graph"):
        g = [r for r in rows if tag in r["tags"]]
        if not g:
            continue
        parts = {k: sum(r["status"] == k for r in g) for k in STATUS}
        if sum(parts.values()) != len(g):
            raise ValueError("Lost denominator")
        counts.append(dict(support=tag, n=len(g), **parts))
        stable = [r for r in g if r["status"] == "stable"]
        for name in (
            "stable",
            "correct",
            "fresh",
            "correct_fresh",
            "complete_correct_fresh",
        ):
            group = [
                r
                for r in stable
                if name == "stable" or all(r[k] for k in name.split("_"))
            ]
            if not group:
                continue
            delta = np.array(
                [
                    [r["methods"]["edit"]["hit"] - r["methods"]["repeat"]["hit"]]
                    for r in group
                ]
            )
            mid, lo, hi = interval(delta)[0]
            v = {
                "support": tag,
                "method": name,
                "n": len(g),
                "selected": len(group),
                "before": sum(r["before"] for r in group),
                "hold": sum(r["hold"] for r in group),
                "gain": int((delta == 1).sum()),
                "loss": int((delta == -1).sum()),
                "ppm": int(mid),
                "lo_ppm": int(lo),
                "hi_ppm": int(hi),
            }
            for m in ("repeat", "edit"):
                for k in ("hit", "same", "failed", "harmed", "full"):
                    v[m + "_" + k] = sum(r["methods"][m][k] for r in group)
            effects.append(v)
    return {"counts.csv": counts, "scores.csv": effects}


def run(paired, refs, root, out, first):
    part = "first" if first else "all"
    dm, df = inputs(root / "messages_draw", "all", "draw_edge_messages")
    em, ef = inputs(root / "amount_edit", "all", "edit_message_amount")
    vm, vf = inputs(root / "execute_edit", part, "execute_message_edit")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and not dm["smoke"]
        and dm["paired"] == digest(paired / "paired.json")
        and em["draw"] == digest(root / "messages_draw/protocol.json")
        and vm["draw"] == digest(root / "messages_draw/all/done.json")
        and vm["edit"] == digest(root / "amount_edit/all/done.json")
    ):
        raise ValueError("Mismatched sources")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "compare_visible_repairs",
                    "draw_port_stream",
                    "execute_message_edit",
                    "score_coupled_images",
                    "score_rule_recovery",
                    "score_stitch_program",
                    "solve_local_seam_graph",
                    "repair_rectangular_panels",
                    "summarize_visual_mates",
                    "free_boundary_lengths",
                )
            ),
            "metrics": digest(Path("sewable/eval/metrics.py")),
            "transfer": digest(Path("sewable/eval/sewability.py")),
            "refs": digest(refs),
            "execute": digest(root / "execute_edit/protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "audit_message_edit")[1]
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[112 : 120 if first else 500], 113):
        k = f"case_{i:03d}.json"
        d = checked(root / "messages_draw", df, i)
        e = checked(root / "amount_edit", ef, i)
        v = checked(root / "execute_edit", vf, i)
        if (
            e["input"] != df[k]
            or v["input"] != ef[k]
            or e["tags"] != v["tags"]
            or v["status"] != e["status"]
        ):
            raise ValueError("Changed input")
        if pilot and i <= 120:
            row = checked(out, pilot, i)
            if row["input"] != vf[k]:
                raise ValueError("Pilot drift")
        else:
            row = dict(
                rank=i, source=stamp, input=vf[k], tags=v["tags"], **audit(d, e, v, ref)
            )
            record_json(out / k, row)
        files[k] = digest(out / k)
        rows.append(row)
        if i % 25 == 0:
            print(i, flush=True)
    if len(rows) != (8 if first else 388):
        raise ValueError("Missing inputs")
    finish(out, part, files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
