"""Replay the fixed 16 cases through gather editing, DXF and rest-mesh measurement."""

import argparse
import json
from pathlib import Path

from audit_boundary_lengths import dependencies
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_reserved_motion import candidate
from guard_cut_geometry import failures
from paired8_transfer import convert
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from reserve_motion import BRANCHES, HOST
from role_capacity import EXEC
from run_free_boundary import attempt
from score_coupled_images import displacement
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from trace_reserved_motion import BOUND, classify

from sewable.gen.stitch_program import compact, expand

SPEC = Path("docs/motion-transfer.md")
PRED = "dcf00b19e1195f645cf6d209df7169f42d932bf56e20422def3d5ebcd55b8986"
SOURCES = {
    "role_capacity": "role_capacity",
    "role_execution": "verify_role_draw",
    "motion_trials": "reserve_motion",
    "role_outlines": "draw_role_pool",
    "motion_grade": "grade_reserved_motion",
}
SCHEDULES = ("original", *BRANCHES)
KINDS = ("base", "edit")


def index(root):
    private(root)
    src = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    seals = {k: digest(root / k / "all/done.json") for k in src}
    if not (
        seals["role_capacity"] == BOUND
        and seals["role_execution"] == EXEC
        and seals["role_outlines"] == HOST
        and seals["motion_trials"] == PRED
        and all(
            src["motion_grade"][0]["inputs"][k] == seals[k]
            for k in ("motion_trials", "role_outlines", "role_execution")
        )
    ):
        raise ValueError("Wrong parent run")
    dep = dependencies()
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "inputs": seals,
        "spec": digest(SPEC),
        "helpers": {
            **dep["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "trace_reserved_motion",
                    "audit_boundary_lengths",
                    "verify_boundary_lengths",
                    "paired8_transfer",
                    "guard_cut_geometry",
                    "run_free_boundary",
                    "trace_generated_assembly",
                )
            ),
        },
        "modules": {
            **dep["modules"],
            "compile/dxf": digest(Path("sewable/compile/dxf.py")),
        },
    }
    ids = []
    for i in range(1, 501):
        row = checked(root / "role_capacity", src["role_capacity"][1], i)
        z = row["results"]["program"]
        if z["full"] and not z["fits"]:
            ids.append(i)
    if len(ids) != 16:
        raise ValueError("Changed stratum")
    return src, meta, ids


def gather(ops):
    return next((j for j, o in enumerate(ops) if o[0] == "gather"), None)


def increase(ops, j):
    if ops[j][0] != "gather":
        raise ValueError("Expected gather")
    changed = list(ops)
    changed[j] = [*ops[j][:3], 1.05 * ops[j][3]]
    return changed


def facts(p, ops, truth):
    def bad(req):
        return [k for k, o in enumerate(req) if residual(p, o) > 3]

    return {"structural": int(not failures(p)), "bad": bad(truth), "own_bad": bad(ops)}


def reconstruct(root, src, i):
    name = f"case_{i:03d}.json"
    sig = {k: v[1][name] for k, v in src.items()}
    r, g, t, d, h = [checked(root / k, v[1], i) for k, v in src.items()]
    if (
        any(
            h["input"][k] != sig[k]
            for k in ("role_execution", "motion_trials", "role_outlines")
        )
        or r["input"]["role_execution"] != sig["role_execution"]
    ):
        raise ValueError("Missing provenance")
    z = h["scores"]["program"]
    tag = classify(r, z["original"])
    if tag not in ("within20", "within30", "above30", "no_solution"):
        raise ValueError("Wrong subgroup")
    obj = d["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]

    def key(o):
        return pair(*o[1:3])

    ops = sorted(expand(obj, d["rules"]["program"]), key=key)
    j = gather(ops)
    rec = t["trials"][t["owners"]["program"]]
    old = restore(p, **d["solutions"]["program"]["step"])
    bucket = {}
    layout = {}
    for s in SCHEDULES:
        if s == "original" or rec[s] != "accepted":
            q = old
        else:
            q, _ = candidate(p, rec, s, ops, failures(p))
        if round(1000 * displacement(p, q)) != z[s]["peak_um"]:
            raise ValueError("Changed motion")
        bucket[s, "base"] = (q, ops)
        layout[s] = {
            "joint": z[s]["joint"],
            "status": "absent",
            "diff_um": round(1000 * displacement(old, q)),
        }
        if j is not None:
            edit = increase(ops, j)
            v = attempt(q, edit, True, True)
            layout[s].update(status=v["status"], step=v)
            if v["status"] == "ok":
                u = restore(q, **v["step"])
                if displacement(q, u) > 10.00001 or failures(u) - failures(q):
                    raise ValueError("Invalid edit")
                bucket[s, "edit"] = (u, edit)
    truth = sorted(g["proof"]["initial"]["ops"], key=key)
    if list(map(key, ops)) != list(map(key, truth)) or (
        j is not None and compact(ops[j][:3]) != compact(truth[j][:3])
    ):
        raise ValueError("Wrong edited direction")
    distinct = int(layout["direct"]["diff_um"] > 0 and ("direct", "edit") in bucket)
    cases = {}
    for (s, k), (q, req) in bucket.items():
        y = truth if k == "base" else increase(truth, j)
        scores = facts(q, req, y)
        if k == "base" and (
            len(scores["bad"]) != z[s]["over"]
            or len(scores["own_bad"]) != z[s]["self_bad"]
            or scores["structural"] + z[s]["t1_fail"] != 1
        ):
            raise ValueError("Analytic replay changed")
        cases[s, k] = (q, req, y, scores)
    return cases, {
        "input": sig,
        "group": tag,
        "layout": layout,
        "target": j,
        "distinct": distinct,
    }


def check_case(folder, cases, row):
    details = {}
    cache = {}
    for (s, k), (q, ops, truth, shape) in cases.items():
        key = compact([q.to_json(), ops, truth])
        if key not in cache:
            cache[key] = dict(
                analytic=shape,
                **{
                    stage: convert(folder, q, ops, truth, stage)
                    for stage in ("dxf", "mesh")
                },
            )
        details[s + "_" + k] = cache[key]
    return dict(**row, proof=details)


def indicators(z, j):
    ans = {}
    for stage in ("analytic", "dxf", "mesh"):
        v = z.get(stage, {})
        ok = v.get("structural", 0)
        ans[stage + "_valid"] = ok
        ans[stage + "_pass"] = int(ok and not v["bad"] and not v["own_bad"])
        ans[stage + "_target"] = int(
            ok and j is not None and j not in v["bad"] and j not in v["own_bad"]
        )
        if stage != "analytic":
            ans[stage + "_error"] = int("exception" in v)
            for side in ("bad", "own_bad"):
                a = set(z.get("analytic", {}).get(side, ()))
                b = set(v.get(side, ()))
                ans[stage + "_" + side + "_new"] = len(b - a) if ok else 0
                ans[stage + "_" + side + "_fixed"] = len(a - b) if ok else 0
    ans["retained"] = int(all(ans[k + "_pass"] for k in ("analytic", "dxf", "mesh")))
    ans["target_retained"] = int(
        all(ans[k + "_target"] for k in ("analytic", "dxf", "mesh"))
    )
    return ans


def tables(rows):
    out = []
    prior = {}
    for s in SCHEDULES:
        for k in KINDS:
            vs = [r["proof"].get(s + "_" + k, {}) for r in rows]
            zs = [indicators(v, r["target"]) for v, r in zip(vs, rows, strict=True)]
            hits = [z["retained"] for z in zs]
            if s == "original":
                prior[k] = hits
            out.append(
                dict(
                    schedule=s,
                    variant=k,
                    n=len(rows),
                    available=sum(map(bool, vs)),
                    no_gather=sum(r["target"] is None for r in rows),
                    solver_failed=sum(
                        r["layout"][s]["status"] == "solver_failed" for r in rows
                    )
                    if k == "edit"
                    else 0,
                    **{field: sum(z[field] for z in zs) for field in zs[0]},
                    gain=sum(x > y for x, y in zip(hits, prior[k], strict=True)),
                    loss=sum(x < y for x, y in zip(hits, prior[k], strict=True)),
                )
            )
    return {"conversion_motion.csv": out}


def run(root, first, published):
    src, meta, ids = index(root)
    out = root / "motion_transfer"
    if published:
        old, saved = inputs(out, "all", Path(__file__).stem)
        if old != meta:
            raise ValueError("Changed protocol")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", meta)
        saved = {}
    pilot = None if first else inputs(out, "first", Path(__file__).stem)[1]
    rows = []
    for i in ids[:1] if first else ids:
        name = f"case_{i:03d}.json"
        cases, descriptor = reconstruct(root, src, i)
        row = json.loads(
            compact(
                dict(
                    rank=i,
                    source=digest(out / "protocol.json"),
                    **check_case(out, cases, descriptor),
                )
            )
        )
        if (published and checked(out, saved, i) != row) or (
            pilot and i == ids[0] and checked(out, pilot, i) != row
        ):
            raise ValueError("Conversion changed")
        if not published:
            record_json(out / name, row)
            saved[name] = digest(out / name)
        rows.append(row)
    part = "first" if first else "all"
    data = {} if first else tables(rows)
    if not published:
        finish(out, part, saved, data)
    for k, v in data.items():
        if (
            published
            and not render(v)
            == (Path("reports") / k).read_bytes()
            == (out / "all" / k).read_bytes()
        ):
            raise ValueError("Changed report")
        print(k, digest(out / "all" / k), render(v).decode())
    print(
        "eligible", sum(r["distinct"] for r in rows), digest(out / part / "done.json")
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
