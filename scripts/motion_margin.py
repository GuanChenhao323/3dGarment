"""Compare a fixed margin with per-format scaling on generated directed seam requests."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from audit_boundary_lengths import errors, failed, lengths
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_reserved_motion import candidate, regrade
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from paired8_transfer import convert
from predict_stitch_program import digest, record_json
from protected_projection import Problem, geometry
from reserve_motion import safe
from run_free_boundary import mapping_of
from score_coupled_images import displacement
from score_rule_recovery import expected
from score_stitch_program import parse_output
from seam_fragments import signature
from shared_lengths import DIAGONALS, slopes
from transfer_role_motion import facts, index, indicators

from sewable.gen.stitch_program import compact, expand

SPEC = Path("docs/motion-margin.md")
LOCK = "f58e202b65fd3ddfe8fb74922aafd6c8d5c1ab8e8eed921a8be0763427f6df3c"
FORMATS = {"analytic": "analytic", "dxf": "metric", "mesh": "mesh25"}
POLICIES = ("fixed", "scaled")


def violations(sizes, ops):
    return {k: failed(errors(sizes[v], ops)) for k, v in FORMATS.items()}


def parameters(sizes, op, variant):
    if variant == "fixed":
        yield 1.0, 1.0, 2.90
        return
    if variant != "scaled":
        raise ValueError("Invalid policy")
    for k in FORMATS.values():

        def scale(ref, k=k):
            key = tuple(ref)
            a = sizes["analytic"][key]
            return sizes[k][key] / a if a > 1e-8 else 1.0

        yield scale(op[1]), scale(op[2]), 2.98 if k == "metric" else 2.99


def adjust(p, q, ops, sizes, mode):
    model = Problem()
    shifts, dl = geometry(q, q, model)
    for (k, i), xy in shifts.items():
        offset = q.panels[k].vertices[i] - p.panels[k].vertices[i]
        for u in DIAGONALS:
            terms = list(zip(xy, u, strict=True))
            model.row(terms, -1.0, 1.0)
            model.row(terms, -30.0 - offset @ u, 30.0 - offset @ u)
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


def combined(p, z, step):
    panels = {}
    for k, part in p.panels.items():
        new = z.panels[k]
        panels[k] = {
            "shift": (new.vertices - part.vertices).tolist(),
            "length": [
                None
                if d is None
                else float(f.length() - e.length())
                if e.length() > 1e-7
                else 0.0
                for e, f, d in zip(
                    part.edges, new.edges, step["panels"][k]["length"], strict=True
                )
            ],
        }
    return {"panels": panels, "turn": True, "radius": 30.0}


def restore_checked(p, q, step):
    z = restore(q, step)
    if displacement(p, z) > 30.00001 or displacement(q, z) > 1.00001:
        raise ValueError("Exceeded motion")
    # The new coordinates must also be representable from the raw contours in one step.
    replay = restore(p, combined(p, z, step))
    for k, panel in z.panels.items():
        for a, b in zip(panel.edges, replay.panels[k].edges, strict=True):
            if (
                not np.allclose(a.pts, b.pts, atol=1.0e-5, rtol=0)
                or abs(a.length() - b.length()) > 1.0e-5
            ):
                raise ValueError("Not a single bounded deformation")
    return z


def propose(p, q, ops, sizes, bad, m):
    if bad["analytic"]:
        return {"status": "unsatisfied"}
    if not any(bad.values()):
        return {"status": "already"}
    step = adjust(p, q, ops, sizes, m)
    if step is None:
        return {"status": "limit"}
    try:
        z = restore_checked(p, q, step)
    except ValueError as e:
        return {"status": "budget", "reason": str(e)}
    if not safe(q, z, failures(q)) or not safe(p, z, failures(p)):
        return {"status": "safety"}
    after = violations(lengths(z), ops)
    if any(after[k] - bad[k] for k in bad):
        return {"status": "lost"}
    if after == bad:
        return {"status": "unchanged"}
    return {
        "status": "accepted",
        "step": step,
        "delta_um": round(displacement(q, z) * 1000),
    }


def drawing(root, src, i):
    t, d = [checked(root / k, src[k][1], i) for k in ("motion_trials", "role_outlines")]
    obj = d["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    ops = sorted(expand(obj, d["rules"]["program"]), key=lambda o: pair(*o[1:3]))
    rec = t["trials"][t["owners"]["program"]]
    if rec["direct"] == "accepted":
        q, _ = candidate(p, rec, "direct", ops, failures(p))
    else:
        q = restore(p, **d["solutions"]["program"]["step"])
    return p, q, ops, obj


def plans(root, src, i):
    p, q, ops, _ = drawing(root, src, i)
    sizes = lengths(q)
    bad = violations(sizes, ops)
    return {k: propose(p, q, ops, sizes, bad, k) for k in POLICIES}


def crossings(q, proof, truth):
    sizes = lengths(q)
    raw = errors(sizes["analytic"], truth)
    events = []
    for k, f in FORMATS.items():
        vals = errors(sizes[f], truth)
        if not proof[k]["structural"] and k != "analytic":
            raise ValueError("Need structurally valid parent")
        if sorted(failed(vals)) != proof[k]["bad"]:
            raise ValueError("Different conversion")
        for i in sorted(failed(vals) - failed(raw)):
            events.append(
                {
                    "stage": k,
                    "kind": truth[i][0],
                    "index": i,
                    "start": raw[i],
                    "excess": vals[i] - 3,
                }
            )
    return events


def evaluate(root, out, src, i, archive, row, ref):
    p, q, ops, obj = drawing(root, src, i)
    g = checked(root / "role_execution", src["role_execution"][1], i)
    h = checked(root / "motion_grade", src["motion_grade"][1], i)
    b = checked(
        root / "boundary_role_pool_grade", src["boundary_role_pool_grade"][1], i
    )
    trace = as_trace(g["proof"]["initial"])
    truth = trace["oracle"]
    before = archive["proof"]["direct_base"]
    orig = h["scores"]["program"]["direct"]
    if (
        facts(q, ops, truth) != before["analytic"]
        or archive["layout"]["direct"]["joint"] != orig["joint"]
    ):
        raise ValueError("Lost parent")
    events = crossings(q, before, truth)
    choices = {}
    for m in ("direct", *POLICIES):
        alt = row["plans"].get(m, {"status": "original"})
        if alt["status"] == "accepted":
            z = restore_checked(p, q, alt["step"])
            ctx = mapping_of(p, ref, trace)
            score, proof = regrade(
                p,
                z,
                ctx,
                trace,
                g["scores"]["raw"],
                b["base"]["latent"]["exact"],
                ops,
                expected(*ctx[:2]),
                obj,
            )
            conv = dict(
                analytic=facts(z, ops, truth),
                **{k: convert(out, z, ops, truth, k) for k in ("dxf", "mesh")},
            )
        else:
            score, proof, conv = orig, None, before
        choices[m] = {
            "status": alt["status"],
            "score": score,
            "proof": proof,
            "formats": conv,
            "shift": alt.get("delta_um", 0),
            "retained": score["joint"] * indicators(conv, None)["retained"],
        }
    return {"events": events, "choices": choices}


def tables(rows):
    cross = []
    scores = []
    for label in ("all", "gained"):
        group = [
            r
            for r in rows
            if label == "all" or r["choices"]["direct"]["score"]["joint"]
        ]
        for k in ("dxf", "mesh"):
            e = [x for r in group for x in r["events"] if x["stage"] == k]
            kinds = Counter(a["kind"] for a in e)
            cross.append(
                {
                    "group": label,
                    "stage": k,
                    "n": len(group),
                    "new": len(e),
                    "equal": kinds["seam_equal"],
                    "gather": kinds["gather"],
                    "ease": kinds["ease"],
                    "close": sum(a["start"] >= 2.98 for a in e),
                    "tiny": sum(a["excess"] <= 0.01 for a in e),
                    "peak_nm": round(max((a["excess"] for a in e), default=0.0) * 1e6),
                }
            )
    for m in ("direct", *POLICIES):
        v = [r["choices"][m] for r in rows]
        a = [r["choices"]["direct"] for r in rows]
        c = Counter(x["status"] for x in v)
        scores.append(
            dict(
                method=m,
                n=len(v),
                **{
                    k: c[k]
                    for k in (
                        "original",
                        "unsatisfied",
                        "already",
                        "accepted",
                        "safety",
                        "limit",
                        "budget",
                        "lost",
                        "unchanged",
                    )
                },
                extra_um=max(x["shift"] for x in v),
                **{
                    k: sum(x["score"][k] for x in v)
                    for k in ("verified", "joint", "t2")
                },
                joint_lost=sum(
                    x["score"]["joint"] < y["score"]["joint"]
                    for x, y in zip(v, a, strict=True)
                ),
                retained=sum(x["retained"] for x in v),
                gain=sum(
                    x["retained"] > y["retained"] for x, y in zip(v, a, strict=True)
                ),
                loss=sum(
                    x["retained"] < y["retained"] for x, y in zip(v, a, strict=True)
                ),
                **{
                    k: round(sum(x["score"][k] for x in v) / len(v))
                    for k in ("iou_ppm", "f1_ppm")
                },
            )
        )
    return {"margins_crossings.csv": cross, "margins_scores.csv": scores}


def run(root, paired, refs, first, grade, published):
    src, _, ids = index(root)
    pred = root / "margin_plan"
    old = root / "motion_transfer"
    if digest(old / "all/done.json") != LOCK:
        raise ValueError("Different selection")
    out = root / "margin_grade" if grade else pred
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "spec": digest(SPEC),
        "grade": grade,
        "selection": LOCK,
        "helpers": signature(
            (
                "transfer_role_motion",
                "audit_boundary_lengths",
                "protected_projection",
                "shared_lengths",
                "grade_reserved_motion",
                "free_boundary_lengths",
                "verify_boundary_lengths",
                "paired8_transfer",
            )
        ),
    }
    if grade:
        from score_coupled_images import cohort

        a, f = inputs(pred, "all", Path(__file__).stem)
        if (
            a != {**meta, "grade": False}
            or digest(refs) != src["role_execution"][0]["refs"]
        ):
            raise ValueError("Prediction changed")
        meta.update(plans=digest(pred / "all/done.json"), refs=digest(refs))
        h = inputs(old, "all", "transfer_role_motion")[1]
        y = cohort(paired, refs)
        src["boundary_role_pool_grade"] = inputs(
            root / "boundary_role_pool_grade", "all", "grade_role_pool"
        )
        if (
            digest(root / "boundary_role_pool_grade" / "all/done.json")
            != src["role_execution"][0]["control"]
        ):
            raise ValueError("Control changed")
    if published:
        previous, saved = inputs(out, "all", Path(__file__).stem)
        if previous != meta:
            raise ValueError("Different protocol")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", meta)
        saved = {}
    pilot = None if first else inputs(out, "first", Path(__file__).stem)[1]
    rows = []
    for i in ids[:1] if first else ids:
        name = f"case_{i:03d}.json"
        data = (
            evaluate(
                root, out, src, i, checked(old, h, i), checked(pred, f, i), y[i - 1]
            )
            if grade
            else {"plans": plans(root, src, i)}
        )
        row = json.loads(
            compact(dict(rank=i, source=digest(out / "protocol.json"), **data))
        )
        if (published and checked(out, saved, i) != row) or (
            pilot and i == ids[0] and checked(out, pilot, i) != row
        ):
            raise ValueError("Replay changed")
        if not published:
            record_json(out / name, row)
            saved[name] = digest(out / name)
        rows.append(row)
    part = "first" if first else "all"
    reports = tables(rows) if grade and not first else {}
    if not published:
        finish(out, part, saved, reports)
    for k, v in reports.items():
        if (
            published
            and not render(v)
            == (out / "all" / k).read_bytes()
            == (Path("reports") / k).read_bytes()
        ):
            raise ValueError("Changed report")
        print(k, digest(out / part / k), render(v).decode())
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--grade", action="store_true")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
