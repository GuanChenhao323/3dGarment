"""Keep network roles, route amounts and separate unavailable-name fallback from routing."""

import argparse
import json
from pathlib import Path

from bound_paired_assignments import DRAW
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from select_by_draft import ARMS, predictions
from trace_paired_policy_disagreement import operations

from sewable.gen.stitch_program import expand

POLICIES = ("reader", "ease", "floor", "mixed", "median", "procedure")


def combine(main, base):
    candidates = {k: [] for k in POLICIES}
    stats = {"ease": 0, "floor": 0, "variable": 0, "disagree": 0}
    lookup = {pair(*op[1:3]): op for op in base}
    if len(lookup) != len(base):
        raise ValueError("Repeated lookup")
    for op in sorted(main, key=lambda a: pair(*a[1:3])):
        b = lookup.pop(pair(*op[1:3]))
        use = {"procedure"}
        if b[0] != op[0] or (op[0] != "seam_equal" and b[1] != op[1]):
            stats["disagree"] += 1
        elif op[0] != "seam_equal":
            if b[2] != op[2] or op[0] not in ("ease", "gather"):
                raise ValueError("Wrong direction")
            kind = (
                "ease"
                if b[0] == "ease"
                else "floor"
                if abs(b[3] - 1.1) <= 1e-6
                else "variable"
            )
            stats[kind] += 1
            use.add("median")
            if kind != "variable":
                use.update(("mixed", kind))
        for k, values in candidates.items():
            values.append(b if k in use else op)
    if lookup:
        raise ValueError("Missing operations")
    return {"candidates": candidates, "stats": stats}


def compose(text, draft, old):
    status = draft["status"]
    if (status == "rejected") != ("invalid" in old):
        raise ValueError("Different generation")
    if status == "rejected":
        return {"status": status}
    base = operations(old, "procedure")
    if status == "ok":
        g = json.loads(text)
        g.pop("relations", None)
        reader = expand(g, draft["codes"]["program"])
    elif status in ("unsupported", "unknown_slot"):
        reader = base
    else:
        raise ValueError("Unexpected result")
    return dict(status=status, **combine(reader, base))


def run(validation, draw, head, first):
    part = "first" if first else "all"
    out = head / "mix"
    if (
        not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve())
        or digest(draw / "all/done.json") != DRAW
    ):
        raise ValueError("Unexpected study")
    _, hf = inputs(head, "all", "read_draft_edges")
    _, df = inputs(draw, "all", "project_stitch_addresses")
    data, text = predictions(validation)
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "head": digest(head / "all/done.json"),
            "draw": DRAW,
            "helpers": signature(
                (
                    "select_by_draft",
                    "read_draft_edges",
                    "compare_visible_repairs",
                    "trace_paired_policy_disagreement",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "compose_draft_amounts")[1]
    files = {}
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        d = checked(draw, df, i)
        p = checked(head, hf, i)
        if d["design"] != data["cases"][i - 1]["design_id"]:
            raise ValueError("Wrong image")
        mixes = {
            a: compose(text[a][i - 1], p["drafts"][a], d["drawings"][a]) for a in ARMS
        }
        obj = {
            "rank": i,
            "source": h,
            "input": hf[name],
            "old": df[name],
            "mixes": mixes,
        }
        if pilot and i <= 120 and checked(out, pilot, i) != obj:
            raise ValueError("Pilot drift")
        record_json(out / name, obj)
        files[name] = digest(out / name)
    finish(out, part, files)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "draw", "head"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
