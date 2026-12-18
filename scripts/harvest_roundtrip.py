"""Trace cut and directed-length failures from harvested to decoded references."""

import argparse
import json
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import optimize, restore
from guard_cut_geometry import failures
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort, displacement
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.check.seamline import seam_line_residual
from sewable.core.constraints import ConstraintGraph
from sewable.core.pattern import Pattern
from sewable.gen.data import filter_graph
from sewable.gen.schema import _safe_name, constraints_text, geometry_text
from sewable.gen.stitch_program import compact

SPEC = Path("docs/harvest-roundtrip.md")
LOCK = "436f0a2e064a23f41a3c48a0ee4f4165b8f39b4d6304d1550560d40f5dcd1610"
ARMS = ("harvest", "ratio", "geometry", "decoded")
KINDS = ("seam_equal", "ease", "gather")
FLAGS = ("program_warning", "program_mismatch_unexplained", "intent_uncertain")


def locate(ref, folders):
    k = ref["garment_id"]
    if (
        not k
        or Path(k).name != k
        or ref["split"] != "val"
        or ref["compact_mirror"]
        or ref["meta"]["perturb_geometry"] is not None
    ):
        raise ValueError("Wrong reference")
    cand = [d for d in folders if (d / (k + ".pattern.json")).is_file()]
    if len(cand) != 1:
        raise ValueError("Ambiguous harvest record")
    a, b = [cand[0] / (k + "." + s + ".json") for s in ("pattern", "constraints")]
    p = Pattern.load(a)
    g = filter_graph(
        ConstraintGraph.load(b),
        ref["meta"]["target_types"],
        drop_uncertain=False,
        include_program_mismatch_unexplained=True,
    )
    if (
        geometry_text(p, g, stitch_lengths=True) != ref["geometry_text"]
        or constraints_text(p, g) != ref["messages"][-1]["content"][0]["text"]
    ):
        raise ValueError("Cannot reproduce the frozen label")
    return p, g, [digest(a), digest(b)]


def cut(p):
    return dict(Counter(key[1] for key in failures(p).elements()))


def minimum(q, ops):
    if all(residual(q, op) <= 3 for op in ops):
        return {"status": "already", "radius": 0.0, "cut": cut(q)}
    sol = optimize(q, ops, turn=True, hard=True)
    if sol is None:
        return {"status": "infeasible", "radius": None, "cut": None}
    z = restore(q, sol)
    err = max(residual(z, op) for op in ops)
    if err > 3.00001 or displacement(q, z) > sol["radius"] + 1e-5:
        raise ValueError("Bad witness")
    return {
        "status": "solution",
        "radius": sol["radius"],
        "peak": err,
        "cut": cut(z),
        "step": sol,
    }


def compare(p, g, q, h):
    old = expected(p, g)
    new = expected(q, h)
    taken = set()
    names = {k: _safe_name(k, taken) for k in p.panels}
    if set(names.values()) != set(q.panels) or len(old) != len(new):
        raise ValueError("Wrong addresses")
    rows = []
    ops = []
    seen = set()
    for key, (kind, donor, r, _) in old.items():
        a, b = key if donor == key[0] else key[::-1]
        x, y = [(names[u], v) for u, v in (a, b)]
        other = tuple(sorted((x, y)))
        k, d, v, _ = new[other]
        if (k, d) != (kind, x) or other in seen:
            raise ValueError("Changed sewing relation")
        seen.add(other)
        op = [k, x, y] if v is None else [k, x, y, v]
        ops.append(op)
        c = g.seam_relation_for_stitch(a, b)
        aa, bb = p.edge(a).length(), p.edge(b).length()
        xx, yy = q.edge(x).length(), q.edge(y).length()
        errors = [
            seam_line_residual(k, u, w, t)
            for u, w, t in ((aa, bb, r), (aa, bb, v), (xx, yy, r), (xx, yy, v))
        ]
        if abs(errors[-1] - residual(q, op)) > 1e-8:
            raise ValueError("Inconsistent measurement")
        rows.append(
            {
                "kind": k,
                "flags": [label for label in FLAGS if c.meta.get(label)],
                "edge": [x, y],
                "raw": [aa, bb, r],
                "stored": [xx, yy, v],
                "errors": dict(zip(ARMS, errors, strict=True)),
            }
        )
    return {
        "seams": rows,
        "original": cut(p),
        "stored": cut(q),
        "witness": minimum(q, ops),
    }


def statistics(items):
    total = []
    detail = []
    t1 = []
    for tag in ("all", "novel", "familiar", "other"):
        group = [r for r in items if tag == "all" or r["stratum"] == tag]
        z = {"support": tag, "n": len(group)}
        for a in ARMS:
            z[a + "_bad"] = sum(
                any(s["errors"][a] > 3.0 for s in r["seams"]) for r in group
            )
        for key in ("original", "stored"):
            z[key + "_cut"] = sum(bool(r[key]) for r in group)
            arm = "decoded" if key == "stored" else "harvest"
            z[key + "_clean"] = sum(
                not r[key] and all(s["errors"][arm] <= 3.0 for s in r["seams"])
                for r in group
            )
            for issue in sorted({x for r in group for x in r[key]}):
                t1.append(
                    {
                        "support": tag,
                        "geometry": key,
                        "issue": issue,
                        "designs": sum(issue in r[key] for r in group),
                        "events": sum(r[key].get(issue, 0) for r in group),
                    }
                )
        z["new_cut"] = sum(not r["original"] and bool(r["stored"]) for r in group)
        z["lost_cut"] = sum(bool(r["original"]) and not r["stored"] for r in group)
        w = [r["witness"] for r in group]
        z["infeasible"] = sum(s["radius"] is None for s in w)
        for lim in (10, 30):
            fits = [
                s for s in w if s["radius"] is not None and s["radius"] <= lim + 1e-6
            ]
            z[f"within{lim}"] = len(fits)
            z[f"clean{lim}"] = sum(not s["cut"] for s in fits)
        total.append(z)
        for kind in ("all", *KINDS):
            rows = [
                s
                for r in group
                for s in r["seams"]
                if kind == "all" or s["kind"] == kind
            ]
            b = {"support": tag, "kind": kind, "n": len(rows)}
            for a in ARMS:
                b[a] = sum(s["errors"][a] > 3.0 for s in rows)
            failed = [s for s in rows if s["errors"]["harvest"] > 3.0]
            b["persistent"] = sum(s["errors"]["decoded"] > 3.0 for s in failed)
            b["introduced"] = b["decoded"] - b["persistent"]
            b["removed"] = b["harvest"] - b["persistent"]
            for f in FLAGS:
                b[f] = sum(f in s["flags"] for s in failed)
            b["unflagged"] = sum(not s["flags"] for s in failed)
            b["above10"] = sum(s["errors"]["harvest"] > 10.0 for s in failed)
            b["above30"] = sum(s["errors"]["harvest"] > 30.0 for s in failed)
            b["peak_um"] = round(
                1000 * max((s["errors"]["harvest"] for s in rows), default=0.0)
            )
            detail.append(b)
    return {
        "roundtripref_cases.csv": total,
        "roundtripref_seams.csv": detail,
        "roundtripref_cut.csv": t1,
    }


def run(root, paired, refs, first, published):
    private(root)
    dim = root / "witness_dimensions"
    _, index = inputs(dim, "all", "witness_dimensions")
    stats = refs.parent / "sft.stats.json"
    cfg = read(stats)["cfg"]
    if (
        digest(dim / "all/done.json") != LOCK
        or cfg["target_completeness"] != "carry_declared"
        or not all(
            cfg[x]
            for x in ("include_roles", "include_placement", "stitch_lengths_in_input")
        )
    ):
        raise ValueError("Different build")
    folders = [Path(v).resolve().parent for v in cfg["gcd_index"]]
    if any(
        not d.is_relative_to(Path.home().resolve() / "sim_outputs") for d in folders
    ):
        raise ValueError("Home harvest only")
    truth = cohort(paired, refs)
    out = root / "reference_roundtrip"
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(SPEC),
        "refs": digest(refs),
        "paired": digest(paired / "paired.json"),
        "stats": digest(stats),
        "dimensions": LOCK,
        "helpers": signature(
            (
                "witness_dimensions",
                "free_boundary_lengths",
                "guard_cut_geometry",
                "score_coupled_images",
                "score_rule_recovery",
                "score_stitch_program",
                "solve_local_seam_graph",
                "check_plan_evidence",
                "shared_lengths",
                "direct_gather_mode",
            )
        ),
        "modules": {
            k: digest(Path("sewable") / (k + ".py"))
            for k in (
                "core/geometry",
                "core/pattern",
                "core/constraints",
                "gen/data",
                "gen/schema",
                "check/seamline",
                "check/t1_cut",
            )
        },
    }
    if published:
        old, saved = inputs(out, "all", Path(__file__).stem)
        if old != meta:
            raise ValueError("Different protocol")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", meta)
        saved = {}
    prior = None if first else inputs(out, "first", Path(__file__).stem)[1]
    items = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        ref = truth[i - 1]
        p, g, hashes = locate(ref, folders)
        q, h = reference(ref)
        row = compare(p, g, q, h)
        tag = "other"
        if name in index:
            a = checked(dim, index, i)
            tag = "novel" if a["novel"] else "familiar"
            v = a["scores"]["both"]
            if (
                int(bool(row["stored"])) != v["cut"]
                or sum(s["errors"]["decoded"] > 3.0 for s in row["seams"])
                != v["supplied_over"]
            ):
                raise ValueError("Wrong substitution")
        row = json.loads(
            compact(
                dict(
                    rank=i,
                    input=hashes,
                    source=digest(out / "protocol.json"),
                    stratum=tag,
                    **row,
                )
            )
        )
        if (published and row != checked(out, saved, i)) or (
            prior and i in PILOT and row != checked(out, prior, i)
        ):
            raise ValueError("Replay failed")
        if not published:
            record_json(out / name, row)
            saved[name] = digest(out / name)
        items.append(row)
        if i % 100 == 0:
            print(i, flush=True)
    part = "first" if first else "all"
    data = {} if first else statistics(items)
    if data and [z["n"] for z in data["roundtripref_cases.csv"]] != [500, 42, 42, 416]:
        raise ValueError("Strata")
    if not published:
        finish(out, part, saved, data)
    for k, v in data.items():
        if (
            published
            and not render(v)
            == (out / part / k).read_bytes()
            == (Path("reports") / k).read_bytes()
        ):
            raise ValueError("Changed report")
        print(k, digest(out / part / k))
    print(part, digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
