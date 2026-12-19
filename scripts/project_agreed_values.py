"""Keep training lookup roles and borrow only same-donor generated gather values."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from paired_endpoint import DEVELOPMENT
from paired_program_peers import DRAW, archive, solve
from predict_stitch_program import digest
from project_stitch_addresses import answers
from score_stitch_program import parse_output
from seam_fragments import signature

PLAN = Path("docs/agreed-gather-values.md")


def transfer(proc, emitted):
    out = []
    agreed = []
    changed = []
    for j, (p, e) in enumerate(zip(proc, emitted, strict=True)):
        if pair(*p[1:3]) != pair(*e[1:3]):
            raise ValueError("Address mismatch")
        if p[0] == "gather" and p[:3] == e[:3]:
            agreed.append(j)
            if p[3] != e[3]:
                changed.append(j)
            out.append([*p[:3], e[3]])
        else:
            out.append(p)
    return out, agreed, changed


def get(item, key):
    v = item["variants"][key]
    if "owner" in v:
        v = item["variants"][v["owner"]]
    if v["status"] != "ok":
        raise ValueError("Unexpected baseline failure")
    return v


def choose(item, text):
    if "invalid" in item:
        return {"use": "rejected", "agreed": [], "changed": []}
    p = get(item, "procedure")["operations"]
    e = get(item, "emitted")["operations"]
    ops, agreed, changed = transfer(p, e)
    rec = {"agreed": agreed, "changed": changed}
    for key in ("procedure", "emitted", "equal", "length"):
        if get(item, key)["operations"] == ops:
            return {**rec, "use": key}
    return {
        **rec,
        "use": "new",
        "solution": solve(parse_output(text, "program")[0], ops),
    }


def run(val, draw, root, first):
    cases, texts, seal = answers(val.parent / "paired", val, False)
    if seal != DEVELOPMENT or digest(draw / "all/done.json") != DRAW:
        raise ValueError("Unexpected predictions")
    _, idx = inputs(draw, "all", "project_stitch_addresses")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "draw": DRAW,
        "seal": seal,
        "helpers": signature(
            (
                "paired_program_peers",
                "solve_local_seam_graph",
                "score_stitch_program",
                "project_stitch_addresses",
                "draw_port_stream",
            )
        ),
    }

    def one(i, name):
        d = checked(draw, idx, i)
        if cases[i - 1]["design_id"] != d["design"]:
            raise ValueError("Mismatched designs")
        return {
            "input": idx[name],
            **choose(d["drawings"]["program"], texts["program"][i - 1]),
        }

    out = root / "agreed_values"
    rows = archive(out, stamp, first, one)
    print(
        "affected, changed, new",
        sum(bool(r["changed"]) for r in rows),
        sum(len(r["changed"]) for r in rows),
        sum(r["use"] == "new" for r in rows),
    )
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "draw", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
