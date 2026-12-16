"""Seal rigid curve motions before independent rematching."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from rigid_panel_links import repair
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand


def replay(e):
    p = parse_output(compact(e["drawing"]["geometry"]), "geometry")[0]
    return p, restore(p, **e["solution"]["step"])


def patch(e):
    z = {
        "valid": 0,
        "cut": 0,
        "changed": 0,
        "probes": 0,
        "bound_um": 0,
        "vertex_um": 0,
        "drift_nm": 0,
        "declined": 0,
        "declined_nm": 0,
        "spike": 0,
        "crossing": 0,
        "tiny": 0,
    }
    if e["drawing"]["status"] != "ok":
        return {"stats": z}
    p, q = replay(e)
    bad = failures(q)
    z.update(valid=1, cut=int(bool(bad)))
    if not bad:
        return {"stats": z}
    reasons = {x[1] for x in bad}
    z.update(
        spike=int("spike" in reasons),
        crossing=int("self_intersection" in reasons),
        tiny=int("degenerate_edge" in reasons),
    )
    if z["tiny"] or failures(p) != bad:
        return {"stats": z}
    obj = e["drawing"]["geometry"]
    panels = list(obj["panels"])
    bound = 0.0
    names = {x[0] for x in bad}
    for i, pan in enumerate(obj["panels"]):
        if pan["name"] not in names:
            continue
        result, n, b = repair(pan)
        z["probes"] += n
        if result is None:
            return {"stats": z}
        bound = max(bound, b)
        panels[i] = result
    new = dict(obj, panels=panels)
    d = {"status": "ok", "geometry": new}
    ev = solve(d, {"independent": e["rules"]})["independent"]
    item = {"drawing": d, "rules": e["rules"], "solution": ev}
    a, b = replay(item)
    ops = expand(new, e["rules"])
    drift = max(
        abs(x.length() - y.length())
        for left, right in ((p, a), (q, b))
        for k in left.panels
        for x, y in zip(left.panels[k].edges, right.panels[k].edges, strict=True)
    )
    shift = max(
        np.abs(q.panels[k].vertices - b.panels[k].vertices).sum(1).max()
        for k in q.panels
    )
    raw_drift = max(
        abs(x.length() - y.length())
        for k in p.panels
        for x, y in zip(p.panels[k].edges, a.panels[k].edges, strict=True)
    )
    if raw_drift > 1e-6 or failures(a):
        raise ValueError("Invalid rigid motion")
    if (
        drift > 1e-6
        or shift > min(10.0, bound + 1e-6)
        or failures(b)
        or any(residual(b, o) > 3 for o in ops)
    ):
        z.update(declined=1, declined_nm=round(drift * 1e6))
        return {"stats": z}
    z.update(
        changed=1,
        bound_um=round(bound * 1000),
        vertex_um=round(shift * 1000),
        drift_nm=round(drift * 1e6),
    )
    return {"stats": z, "entry": item}


def run(root, privileged, first):
    tag = "supplied_guard" if privileged else "guard"
    inp = root / ("supply" if privileged else "draw")
    src = "supply_simultaneous" if privileged else "draw_simultaneous"
    key = "both" if privileged else "separate"
    m, f = inputs(inp, "all", src)
    if not root.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Private only")
    out = root / tag
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "archive": digest(inp / "all/done.json"),
            "plan": digest(Path("docs/rigid-links.md")),
            "key": key,
            "helpers": signature(
                (
                    src,
                    "direct_gather_mode",
                    "draw_port_stream",
                    "compare_vertex_transfer",
                    "rigid_panel_links",
                    "guard_cut_geometry",
                    "score_stitch_program",
                    "solve_local_seam_graph",
                    "free_boundary_lengths",
                    "predict_receiver",
                )
            ),
            "modules": {
                **m["modules"],
                "check/t1_cut": digest(Path("sewable/check/t1_cut.py")),
                "check/config": digest(Path("sewable/check/config.py")),
            },
        },
    )
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "draw_panel_links")[1]
    saved = {}
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        r = checked(inp, f, i)
        eligible = not privileged or bool(r["eligible"])
        obj = patch(r["entries"][r["owners"][key]]) if eligible else {}
        row = json.loads(
            compact(dict(source=h, rank=i, input=f[name], eligible=eligible, **obj))
        )
        if old and i <= 8 and row != checked(out, old, i):
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        if i % 25 == 0:
            print(tag, i, flush=True)
    finish(out, "first" if first else "all", saved)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--privileged", action="store_true")
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
