"""Compare a five percent gather edit to rerunning the unedited solver on the same parent."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from edit_message_amount import measure
from free_boundary_lengths import restore
from free_pair_readout import project
from guard_cut_geometry import failures
from predict_stitch_program import digest, record_json
from score_coupled_images import displacement
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand


def parent(d, e):
    raw = d["drawings"]["program"]["geometry"]
    old = d["solutions"]["program"]["program"]
    if old["status"] != "ok":
        raise ValueError("No original solution")
    p = parse_output(compact(raw), "geometry")[0]
    q = restore(p, **old["step"])
    ops = expand(raw, d["codes"]["program"])
    j = e["index"]
    if j != next(i for i, v in enumerate(ops) if v[0] == "gather") or e["target"] != [
        *ops[j][:3],
        ops[j][3] * 1.05,
    ]:
        raise ValueError("Target changed")
    return q, ops, j


def replay(p, step):
    if step["status"] != "ok":
        return None
    q = restore(p, **step["step"])
    if displacement(p, q) > 10.00001:
        raise ValueError("Edit budget exceeded")
    return q


def execute(d, e):
    if e["status"] != "ok":
        return {"status": e["status"]}
    p, ops, j = parent(d, e)
    target = e["target"]
    adjusted = ops.copy()
    adjusted[j] = target
    jobs = {
        k: sorted(v, key=lambda op: pair(*op[1:3]))
        for k, v in (("repeat", ops), ("edit", adjusted))
    }
    paths = project(jobs, p)
    before = failures(p)
    stats = {}
    for method, path in paths.items():
        q = replay(p, path)
        if q is None:
            continue
        cut = failures(q)
        if cut - before:
            raise ValueError("New cutting error")
        r = measure(p, q, ops, j, target)
        r.update(
            cut_fail=int(bool(cut)),
            all_requests=int(all(residual(q, t) <= 3 for t in adjusted)),
        )
        stats[method] = r
    return {
        "status": "ok",
        "index": j,
        "steps": paths,
        "stats": stats,
        "parent_ok": int(residual(p, ops[j]) <= 3),
        "hold_ok": int(residual(p, target) <= 3),
        "cut_fail": int(bool(before)),
    }


def tables(rows):
    out = []
    for tag in ("all", "unseen", "new_graph"):
        g = [r for r in rows if tag in r["tags"]]
        if not g:
            continue
        valid = [r for r in g if r["status"] == "ok"]
        for subset in ("eligible", "fresh"):
            items = (
                valid
                if subset == "eligible"
                else [r for r in valid if r["parent_ok"] and not r["hold_ok"]]
            )
            if not items:
                continue

            def get(k, items=items):
                return [r["stats"].get(k, {}) for r in items]

            rep = get("repeat")
            edit = get("edit")
            diff = np.array(
                [
                    [a.get("new_pass", 0) - b.get("new_pass", 0)]
                    for a, b in zip(edit, rep, strict=True)
                ]
            )
            mid, lo, hi = interval(diff)[0]
            result = {
                "support": tag,
                "method": subset,
                "n": len(g),
                "selected": len(items),
                "parent_ok": sum(r["parent_ok"] for r in items),
                "hold_ok": sum(r["hold_ok"] for r in items),
                "gain": int((diff == 1).sum()),
                "loss": int((diff == -1).sum()),
                "ppm": int(mid),
                "lo_ppm": int(lo),
                "hi_ppm": int(hi),
            }
            for m, subset_stats in (("repeat", rep), ("edit", edit)):
                result[m + "_failed"] = sum(not v for v in subset_stats)
                for k in ("new_pass", "all_requests", "harmed", "cut_fail", "half"):
                    result[m + "_" + k] = sum(v.get(k, 0) for v in subset_stats)
                moves = [v["motion_um"] for v in subset_stats if v]
                result[m + "_median_um"] = round(np.median(moves)) if moves else ""
            out.append(result)
    return {"scores.csv": out}


def run(root, out, first):
    part = "first" if first else "all"
    dm, df = inputs(root / "messages_draw", "all", "draw_edge_messages")
    em, ef = inputs(root / "amount_edit", "all", "edit_message_amount")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and not dm["smoke"]
        and em["draw"] == digest(root / "messages_draw/protocol.json")
    ):
        raise ValueError("Wrong source")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "compare_visible_repairs",
                    "draw_port_stream",
                    "edit_message_amount",
                    "free_boundary_lengths",
                    "free_pair_readout",
                    "guard_cut_geometry",
                    "score_coupled_images",
                    "score_stitch_program",
                    "solve_local_seam_graph",
                    "repair_rectangular_panels",
                    "run_free_boundary",
                    "summarize_visual_mates",
                )
            ),
            "draw": digest(root / "messages_draw/all/done.json"),
            "edit": digest(root / "amount_edit/all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "execute_message_edit")[1]
    rows = []
    files = {}
    for i in range(113, 121 if first else 501):
        k = f"case_{i:03d}.json"
        d = checked(root / "messages_draw", df, i)
        e = checked(root / "amount_edit", ef, i)
        if e["input"] != df[k]:
            raise ValueError("Changed parent")
        if pilot and i <= 120:
            row = checked(out, pilot, i)
            if row["input"] != ef[k]:
                raise ValueError("Pilot changed")
        else:
            row = dict(
                rank=i, source=stamp, input=ef[k], tags=e["tags"], **execute(d, e)
            )
            record_json(out / k, row)
        files[k] = digest(out / k)
        rows.append(row)
        if i % 25 == 0:
            print(i, flush=True)
    finish(out, part, files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
