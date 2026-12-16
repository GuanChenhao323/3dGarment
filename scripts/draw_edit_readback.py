"""Change one gather amount on a projected image output without any reference pattern."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import length_relation, pair
from direct_gather_mode import finish
from draw_port_stream import checked
from edit_message_amount import lengths
from execute_message_edit import execute, parent, replay
from free_pair_readout import project
from guard_cut_geometry import failures
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from seam_fragments import signature

from sewable.gen.stitch_program import compact

SOURCES = {
    "messages_draw": "draw_edge_messages",
    "amount_edit": "edit_message_amount",
    "execute_edit": "execute_message_edit",
}
NEW = ("read", "visible", "default")
PLAN = Path("docs/edit-readback.md")


def controls(p, ops, j):
    # Only this address, direction and edited role are caller-supplied for Visible.
    kind, donor, receiver, _ = ops[j]
    if kind != "gather":
        raise ValueError("Requested target is not a gather")
    a, b = lengths(p, ops[j])
    observed = max(1.0, a / b)
    # Reconstruct all other roles from the visible endpoints only. Retain no order
    # or direction information from the stored program outside the addressed pair.
    visible = []
    key = pair(donor, receiver)
    for st in p.stitches:
        if pair(st.a, st.b) != key:
            visible.append(length_relation(st.a, st.b, *lengths(p, [None, st.a, st.b])))
    other = ops[:j] + ops[j + 1 :]

    def order(op):
        return pair(*op[1:3])

    def replace(rest, value):
        return sorted([*rest, ["gather", donor, receiver, 1.05 * value]], key=order)

    jobs = {
        "read": replace(other, observed),
        "visible": replace(visible, observed),
        "default": replace(other, 1.1),
    }
    expected = sorted(order(op) for op in ops)
    if len(expected) != len(set(expected)) or any(
        [order(op) for op in v] != expected for v in jobs.values()
    ):
        raise ValueError("Changed stitch addresses")
    return jobs, int(a < b)


def generate(d, e, v, test):
    if e["status"] != v["status"] or e["tags"] != v["tags"]:
        raise ValueError("Changed selection")
    if test:
        replayed = json.loads(compact(execute(d, e)))
        if any(v[k] != x for k, x in replayed.items()):
            raise ValueError("Original edit replay failed")
    if v["status"] != "ok":
        return {"status": v["status"]}
    p, ops, j = parent(d, e)
    if v["index"] != j:
        raise ValueError("Retargeted")
    jobs, floor = controls(p, ops, j)
    paths = project(jobs, p)
    before = failures(p)
    stats = {}
    for k, path in paths.items():
        q = replay(p, path)
        if q is not None:
            cut = failures(q)
            if cut - before:
                raise ValueError("New cutting defect")
            stats[k] = {"cut_fail": int(bool(cut))}
    return {
        "status": "ok",
        "index": j,
        "floor": floor,
        "requests": jobs,
        "steps": paths,
        "stats": stats,
    }


def upstream(root):
    meta, files = {}, {}
    for k, script in SOURCES.items():
        meta[k], files[k] = inputs(root / k, "all", script)
    links = {k: digest(root / k / "all/done.json") for k in SOURCES}
    if (
        meta["messages_draw"]["smoke"]
        or meta["amount_edit"]["draw"] != digest(root / "messages_draw/protocol.json")
        or meta["execute_edit"]["draw"] != links["messages_draw"]
        or meta["execute_edit"]["edit"] != links["amount_edit"]
    ):
        raise ValueError("Different source generation")
    return meta, files, links


def rows_for(root, files, i):
    name = f"case_{i:03d}.json"
    sig = {k: f[name] for k, f in files.items()}
    d, e, v = [checked(root / k, files[k], i) for k in SOURCES]
    if e["input"] != sig["messages_draw"] or v["input"] != sig["amount_edit"]:
        raise ValueError("Broken source chain")
    return d, e, v, sig


def run(root, first):
    private(root)
    meta, files, links = upstream(root)
    out = root / "readback_draw"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": links,
            "plan": digest(PLAN),
            "paired": meta["messages_draw"]["paired"],
            "helpers": {
                **meta["execute_edit"]["helpers"],
                **signature(
                    (
                        *SOURCES.values(),
                        "compare_vertex_transfer",
                        "direct_gather_mode",
                        "plan_conditional_links",
                        "solve_shared_lengths",
                        "seam_fragments",
                        "predict_stitch_program",
                    )
                ),
            },
            "modules": {
                "gen/stitch_program": digest(Path("sewable/gen/stitch_program.py"))
            },
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "draw_edit_readback")[1]
    saved = {}
    for i in range(113, 121 if first else 501):
        d, e, v, sig = rows_for(root, files, i)
        row = json.loads(
            compact(
                dict(
                    rank=i,
                    source=stamp,
                    input=sig,
                    tags=v["tags"],
                    **generate(d, e, v, i <= 120),
                )
            )
        )
        if pilot and i <= 120 and checked(out, pilot, i) != row:
            raise ValueError("Pilot changed")
        name = f"case_{i:03d}.json"
        record_json(out / name, row)
        saved[name] = digest(out / name)
        if i % 25 == 0:
            print("draw", i, flush=True)
    finish(out, "first" if first else "all", saved)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
