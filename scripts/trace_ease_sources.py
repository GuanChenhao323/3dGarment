"""Trace development ease instructions to their actual harvest provenance."""

import argparse
import math
from pathlib import Path

from audit_harvest_eligibility import VAL
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from trace_native_declarations import ratio, read_shards

from sewable.check.seamline import seam_line_residual
from sewable.core.constraints import ConstraintGraph
from sewable.core.pattern import Pattern
from sewable.gen.schema import RATIO_DECIMALS, _safe_name, geometry_text

PLAN = Path("docs/ease-semantics.md")
SOURCES = ("explicit", "factor", "projection", "other")


def classify(meta, u):
    if "projection" in meta.get("sources", []):
        return "projection"
    if meta.get("declared_via") == "program_geometry":
        return "factor"
    if (
        meta.get("ruffle_unparsed")
        or "ruffle_below_gather_min" not in meta
        or "ruffle" not in meta
    ):
        return "other"
    a, b = meta["ruffle"]
    r = meta["ruffle_below_gather_min"]
    if not (
        min(a, b) > 0
        and 1 < r < 1.1
        and math.isclose(max(a, b) / min(a, b), r, abs_tol=1e-9)
        and math.isclose(r, 1 + u, abs_tol=1e-9)
    ):
        raise ValueError("Inconsistent ruffle factors")
    return "explicit"


def tests(a, b, u):
    if not all(math.isfinite(v) for v in (a, b, u)) or min(a, b, u) < 0:
        raise ValueError("Bad lengths or allowance")
    base = seam_line_residual("ease", a, b, u)
    fixed = seam_line_residual("gather", a, b, 1 + u)
    if fixed + 1e-8 < base:
        raise ValueError("Non-nested tests")
    return [int(base <= 3), int(fixed <= 3)]


def trace(x, ref):
    if (x["design_id"], x["id"]) != (ref["design_id"], ref["garment_id"]):
        raise ValueError("Wrong target")
    p = Pattern.from_json(x["pattern"])
    g = ConstraintGraph.from_json(x["constraints"])
    q, h = reference(ref)
    if geometry_text(p, g, stitch_lengths=True) != ref["geometry_text"]:
        raise ValueError("Changed geometry")
    seen = set()
    names = {k: _safe_name(k, seen) for k in p.panels}
    keys = set()
    result = []
    for s in p.stitches:
        c = g.seam_relation_for_stitch(s.a, s.b)
        a, b = [tuple(c.args[k]) for k in ("a", "b")]
        u, v = (names[a[0]], a[1]), (names[b[0]], b[1])
        d = h.seam_relation_for_stitch(u, v)
        z, f = ratio(c), ratio(d)
        key = pair(u, v)
        if (
            key in keys
            or c.type != d.type
            or tuple(d.args["a"]) != u
            or tuple(d.args["b"]) != v
            or (round(z, RATIO_DECIMALS) if z is not None else None) != f
        ):
            raise ValueError("Rule drift")
        keys.add(key)
        if c.type == "ease":
            result.append(
                {
                    "a": u,
                    "b": v,
                    "u": f,
                    "source": classify(c.meta, z),
                    "shard": tests(p.edge(a).length(), p.edge(b).length(), z),
                    "encoded": tests(q.edge(u).length(), q.edge(v).length(), f),
                }
            )
    if keys != {pair(s.a, s.b) for s in q.stitches} or len(keys) != len(q.stitches):
        raise ValueError("Missing address")
    return {"n": len(keys), "ease": result}


def tables(rows):
    if (
        len(rows) != 500
        or sum(r["n"] for r in rows) != 14266
        or sum(len(r["ease"]) for r in rows) != 1089
    ):
        raise ValueError("Wrong population")
    records = []
    for k in ("all", *SOURCES):
        part = [[s for s in r["ease"] if k in ("all", s["source"])] for r in rows]
        flat = [s for g in part for s in g]
        for stage in ("shard", "encoded"):
            records.append(
                {
                    "source": k,
                    "stage": stage,
                    "designs": sum(bool(g) for g in part),
                    "seams": len(flat),
                    "interval": sum(s[stage][0] for s in flat),
                    "point": sum(s[stage][1] for s in flat),
                    "changed_designs": sum(
                        any(s[stage][0] != s[stage][1] for s in g) for g in part
                    ),
                    "rounded_zero": sum(s["u"] == 0 for s in flat),
                }
            )
    return {"ease_origins.csv": records}


def run(root, paired, refs, shards, first, published):
    private(root)
    out = root / "ease_origins"
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "helpers": signature(
            (
                "audit_harvest_eligibility",
                "trace_native_declarations",
                "score_coupled_images",
                "score_stitch_program",
                "compare_visible_repairs",
                "marginal_draw",
                "draw_port_stream",
            )
        ),
        "modules": {
            k: digest(Path("sewable") / (k + ".py"))
            for k in (
                "core/constraints",
                "core/pattern",
                "core/geometry",
                "check/seamline",
                "gen/schema",
            )
        },
        "paired": digest(paired / "paired.json"),
        "refs": digest(refs),
        "shards": list(VAL),
    }
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Report drift")
        print("Verified ease origins")
        return
    refs_all = cohort(paired, refs)
    ids = PILOT if first else range(1, 501)
    data, hs = read_shards(shards, {refs_all[i - 1]["garment_id"] for i in ids})
    if hs != {f"val-{i:05d}.jsonl": v for i, v in enumerate(VAL)}:
        raise ValueError("Different validation shards")
    rows = []
    for i in ids:
        r = refs_all[i - 1]
        rows.append({"rank": i, **trace(data[r["garment_id"]], r)})
    seal(out, stamp, rows, first, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "shards"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
