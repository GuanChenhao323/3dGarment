"""Project equality subsets and partially executed programs without accessing targets."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from project_stitch_addresses import answers
from score_coupled_images import displacement
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from solve_local_seam_graph import solve_local

from sewable.gen.stitch_program import compact

DRAW = "31c9ba51db699c016a9cdd43bcf3fbdc1a6bbe408788bf33a446d0708c48a6bd"
VALID = "1302ff82b575c0b79bbea9e5fcf79daf635c3fcb54e09a75bb07cba9d356c6bd"
SPEC = Path("docs/exempt-seams.md")
OLD = ("equal", "procedure", "emitted")
NEW = ("ratio", "lookup_mask", "mask", "add_ease", "add_gather")
METHODS = (*OLD, *NEW)


def archive(variants, k):
    r = variants[k]
    if "owner" in r:
        r = variants[r["owner"]]
    if r["status"] != "ok":
        raise ValueError("Unexpected control failure")
    return r


def vertices(p):
    return {k: v.vertices.tolist() for k, v in p.panels.items()}


def close(a, b):
    if min(a, b) < 0 or not np.isfinite([a, b]).all():
        raise ValueError("Invalid lengths")
    return 10 * max(a, b) < 11 * min(a, b)


def choices(control, length):
    equality = control["equal"]
    addresses = [pair(*op[1:3]) for op in equality]
    if (
        len(set(addresses)) != len(addresses)
        or addresses != sorted(addresses)
        or any(x[0] != "seam_equal" for x in equality)
    ):
        raise ValueError("Bad equality baseline")
    flags = {}
    for k in ("procedure", "emitted"):
        seq = control[k]
        if [pair(*x[1:3]) for x in seq] != addresses or any(
            x[0] not in ("seam_equal", "ease", "gather") for x in seq
        ):
            raise ValueError("Changed stitch order")
        flags[k] = sum(
            x[0] == "seam_equal" and compact(x) != compact(y)
            for x, y in zip(seq, equality, strict=True)
        )
    plans = {"ratio": [x for x in equality if close(length(x[1]), length(x[2]))]}
    for key, src, include in (
        ("lookup_mask", "procedure", None),
        ("mask", "emitted", None),
        ("add_ease", "emitted", "ease"),
        ("add_gather", "emitted", "gather"),
    ):
        plans[key] = [x for x in control[src] if x[0] in ("seam_equal", include)]
    if len(plans["add_ease"]) + len(plans["add_gather"]) != len(plans["mask"]) + len(
        equality
    ):
        raise ValueError("Invalid partition")
    return plans, flags


def setup(text, item):
    try:
        p, emitted, _ = parse_output(text, "program")
    except ERRORS as e:
        if item != {"invalid": str(e)}:
            raise ValueError("Changed generation failure") from e
        return None
    rows = {k: archive(item["variants"], k) for k in OLD}
    if compact(rows["emitted"]["operations"]) != compact(emitted):
        raise ValueError("Stale program")
    ctrl = {k: v["operations"] for k, v in rows.items()}
    ops, flags = choices(ctrl, lambda ref: p.edge(tuple(ref)).length())
    if sorted(pair(s.a, s.b) for s in p.stitches) != [
        pair(*x[1:3]) for x in ctrl["equal"]
    ]:
        raise ValueError("Different stitches")
    return p, rows, ops, flags


def project(text, item):
    ready = setup(text, item)
    if ready is None:
        return {"rejected": True}
    p, base, plans, flags = ready
    memo = {compact([]): ("raw", vertices(p), 0.0)}
    for k, row in base.items():
        token = compact(row["operations"])
        if token in memo and compact(row["vertices"]) != compact(memo[token][1]):
            raise ValueError("Ambiguous projection")
        memo[token] = (k, row["vertices"], row["motion"])
    results = {}
    for k, ops in plans.items():
        key = compact(ops)
        if key not in memo:
            try:
                q = solve_local(p, ops)
                motion = displacement(p, q)
            except (ArithmeticError, ValueError, np.linalg.LinAlgError) as e:
                results[k] = {
                    "status": "solver_failed",
                    "error": str(e),
                    "operations": ops,
                }
                continue
            if not 0 <= motion <= 10.00001:
                raise ValueError("Budget exceeded")
            memo[key] = (k, vertices(q), motion)
        owner, verts, dist = memo[key]
        results[k] = {
            "status": "ok",
            "operations": ops,
            "owner": owner,
            "motion": dist,
            "vertices": verts,
        }
    return {"rejected": False, "plans": results, "reversed": flags}


def source(data, validation, draw):
    meta, idx = inputs(draw, "all", "project_stitch_addresses")
    cases, texts, h = answers(data, validation, False)
    if not (
        h == VALID
        and digest(draw / "all/done.json") == DRAW
        and not meta["calibration"]
        and meta["paired"] == digest(data / "paired.json")
        and digest(draw / "all_source.json") == idx["all_source.json"]
        and read(draw / "all_source.json") == {"source": VALID}
        and meta["codec"] == digest(Path("sewable/gen/stitch_program.py"))
    ):
        raise ValueError("Changed source")
    return meta, idx, cases, texts["program"]


def run(root, data, validation, draw, first):
    private(root)
    meta, idx, cases, texts = source(data, validation, draw)
    out = root / "exempt_plans"
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "project_stitch_addresses",
                    "direct_gather_mode",
                    "repair_rectangular_panels",
                    "plan_conditional_links",
                    "compare_vertex_transfer",
                )
            ),
        },
        "spec": digest(SPEC),
        "source_data": DRAW,
        "pred": VALID,
        "paired": meta["paired"],
    }
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    if not first:
        _, old = inputs(out, "first", Path(__file__).stem)
    sig = digest(out / "protocol.json")
    saved = {}
    solved = 0
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        item = checked(draw, idx, i)
        if cases[i - 1]["design_id"] != item["design"] or cases[i - 1]["rank"] != i:
            raise ValueError("Unpaired generator")
        r = project(texts[i - 1], item["drawings"]["program"])
        solved += sum(v.get("owner") == k for k, v in r.get("plans", {}).items())
        row = {"rank": i, "input": idx[name], "source": sig, **r}
        if not first and i <= 8 and checked(out, old, i) != row:
            raise ValueError("Changed pilot")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        if i % 100 == 0:
            print("planned", i, flush=True)
    finish(out, "first" if first else "all", saved)
    print("Additional projections", solved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "data", "validation", "draw"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
