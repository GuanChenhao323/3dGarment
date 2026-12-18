"""Blind conversion margins with cumulative curve-motion limits on the raw drawing."""

import argparse
import json
from pathlib import Path

from audit_boundary_lengths import dependencies, lengths
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from motion_margin import POLICIES, parameters, restore_checked, violations
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from protected_projection import Problem, geometry
from reserve_motion import HOST, safe
from score_coupled_images import displacement
from score_stitch_program import parse_output
from seam_fragments import signature
from shared_lengths import DIAGONALS, slopes, support
from solve_local_seam_graph import residual
from transfer_role_motion import PRED

from sewable.core.geometry import Line
from sewable.gen.stitch_program import compact, expand

SPEC = Path("docs/cumulative-margin.md")
ARMS = ("program", "mode", "measured", "equal")
STATUS = (
    "missing",
    "unsatisfied",
    "preview",
    "already",
    "limit",
    "solver",
    "budget",
    "safety",
    "lost",
    "unchanged",
    "accepted",
)
SOURCES = {"motion_trials": "reserve_motion", "role_outlines": "draw_role_pool"}


def raw_limits(p, q, model, shifts, dl):
    for (k, i), xy in shifts.items():
        offset = q.panels[k].vertices[i] - p.panels[k].vertices[i]
        for u in DIAGONALS:
            terms = list(zip(xy, u, strict=True))
            model.row(terms, -1.0, 1.0)
            model.row(terms, -30.0 - offset @ u, 30.0 - offset @ u)
    # The next LP expresses motion relative to Q. The budget is measured from P.
    for (k, j), col in dl.items():
        panel = p.panels[k]
        e = panel.edges[j]
        if isinstance(e, Line) or e.length() <= 1e-7:
            continue
        a = panel.endpoints[j][0]
        xy = shifts[k, a]
        offset = q.panels[k].vertices[a] - panel.vertices[a]
        length = e.length()
        current = q.panels[k].edges[j].length()
        for corner in support(e):
            for u, h in zip(DIAGONALS, corner, strict=True):
                rate = h / length
                base = offset @ u + (current - length) * rate
                model.row(
                    [*zip(xy, u, strict=True), (col, rate)], -30.0 - base, 30.0 - base
                )


def adjust(p, q, ops, sizes, mode):
    model = Problem()
    shifts, dl = geometry(q, q, model)
    raw_limits(p, q, model, shifts, dl)
    for op in ops:
        a, b = map(tuple, op[1:3])
        x, y = q.edge(a).length(), q.edge(b).length()
        lo, hi = slopes(op)
        slack = model.var(0, None, 1.0)
        for u, v in ((lo, -1.0), (-hi, 1.0)):
            model.row([(dl[a], u), (dl[b], v)], hi=3.0 - u * x - v * y)
            for sa, sb, cap in parameters(sizes, op, mode):
                model.row(
                    [(dl[a], u * sa), (dl[b], v * sb), (slack, -1.0)],
                    hi=cap - u * sa * x - v * sb * y,
                )
    t = model.solve()
    if t is None:
        return None
    panels = {}
    for k, panel in q.panels.items():
        panels[k] = {
            "shift": [t[shifts[k, i]].tolist() for i in range(len(panel.vertices))],
            "length": [
                float(t[dl[k, i]]) if (k, i) in dl else None
                for i in range(len(panel.edges))
            ],
        }
    return {"panels": panels, "turn": True, "radius": 10.0}


def correct(p, q, ops, sizes, bad, mode):
    try:
        step = adjust(p, q, ops, sizes, mode)
    except (ArithmeticError, RuntimeError) as exc:
        return {"status": "solver", "reason": str(exc)[:200]}
    if step is None:
        return {"status": "limit"}
    try:
        z = restore_checked(p, q, step)
    except ValueError as e:
        return {"status": "budget", "reason": str(e)}
    if not safe(q, z, failures(q)) or not safe(p, z, failures(p)):
        return {"status": "safety"}
    try:
        after = violations(lengths(z), ops)
    except (ValueError, ArithmeticError, RuntimeError) as exc:
        return {"status": "preview", "reason": str(exc)[:200]}
    if any(after[k] - bad[k] for k in bad):
        return {"status": "lost"}
    if after == bad:
        return {"status": "unchanged"}
    return {
        "status": "accepted",
        "step": step,
        "delta_um": round(displacement(q, z) * 1000),
        "gains": {k: sorted(bad[k] - after[k]) for k in bad},
    }


def reconstruct(p, obj, t, d, m):
    ops = sorted(expand(obj, d["rules"][m]), key=lambda o: pair(*o[1:3]))
    rec = t["trials"][t["owners"][m]]
    if rec["direct"] == "accepted":
        q = restore(p, rec["trial"])
    else:
        q = restore(p, **d["solutions"][m]["step"])
    if displacement(p, q) > 30.00001:
        raise ValueError("Host budget")
    passed = not any(residual(q, o) > 3 for o in ops)
    if passed != (rec["direct"] in ("satisfied", "accepted")):
        raise ValueError("Changed prediction")
    return q, ops, passed


def plan(p, obj, t, d, m):
    q, ops, passed = reconstruct(p, obj, t, d, m)
    if not passed:
        return {k: {"status": "unsatisfied"} for k in POLICIES}
    try:
        sizes = lengths(q)
        bad = violations(sizes, ops)
    except (ValueError, ArithmeticError, RuntimeError) as exc:
        return {k: {"status": "preview", "reason": str(exc)[:200]} for k in POLICIES}
    if bad["analytic"]:
        raise ValueError("Inconsistent analytic lengths")
    if not any(bad.values()):
        return {k: {"status": "already"} for k in POLICIES}
    return {k: correct(p, q, ops, sizes, bad, k) for k in POLICIES}


def generate(t, d):
    obj = d["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    cache = {}
    out = {}
    for m in ARMS:
        if m in d["missing"]:
            out[m] = {k: {"status": "missing"} for k in POLICIES}
            continue
        owner = t["owners"][m]
        if owner not in cache:
            cache[owner] = plan(p, obj, t, d, m)
        out[m] = cache[owner]
    return out


def run(root, first, replay):
    private(root)
    out = root / "cumulative_plan"
    src = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    if not (
        digest(root / "motion_trials/all/done.json") == PRED
        and digest(root / "role_outlines/all/done.json")
        == HOST
        == src["motion_trials"][0]["host"]
    ):
        raise ValueError("Wrong host")
    dep = dependencies()
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "spec": digest(SPEC),
        "inputs": {"motion_trials": PRED, "role_outlines": HOST},
        "modules": dep["modules"],
        "helpers": {
            **src["motion_trials"][0]["helpers"],
            **dep["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "motion_margin",
                    "transfer_role_motion",
                    "audit_boundary_lengths",
                    "protected_projection",
                    "minimum_seam_radius",
                )
            ),
        },
    }
    if replay:
        old, saved = inputs(out, "all", Path(__file__).stem)
        if old != meta:
            raise ValueError("Changed protocol")
    else:
        saved = {}
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", meta)
    pilot = None if first else inputs(out, "first", Path(__file__).stem)[1]
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: v[1][name] for k, v in src.items()}
        t, d = [checked(root / k, v[1], i) for k, v in src.items()]
        if t["input"] != sig["role_outlines"]:
            raise ValueError("Changed host")
        row = json.loads(
            compact(
                {
                    "rank": i,
                    "source": digest(out / "protocol.json"),
                    "input": sig,
                    "plans": generate(t, d),
                }
            )
        )
        if (replay and row != checked(out, saved, i)) or (
            pilot and i in PILOT and checked(out, pilot, i) != row
        ):
            raise ValueError("Changed plan")
        if not replay:
            record_json(out / name, row)
            saved[name] = digest(out / name)
        if i % 100 == 0:
            print(i, flush=True)
    part = "first" if first else "all"
    if not replay:
        finish(out, part, saved)
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--replay", action="store_true")
    run(**vars(p.parse_args()))
