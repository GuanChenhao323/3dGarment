"""Locate seam discrepancies upstream of the frozen validation strings, without rematching."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature

from sewable.check.seamline import seam_line_residual
from sewable.core.constraints import ConstraintGraph
from sewable.core.pattern import Pattern, load_garmentcode
from sewable.gen.schema import RATIO_DECIMALS, _safe_name, geometry_text

STAGES = ("spec", "shard", "factor", "shape", "decoded")
LIMITS = (3, 10, 30)


def read_shards(folder, wanted):
    rows = {}
    sources = {}
    for f in sorted(folder.glob("val-*.jsonl")):
        h = hashlib.sha256()
        with f.open("rb") as stream:
            for line in stream:
                h.update(line)
                x = json.loads(line)
                k = x["id"]
                if k in wanted:
                    if k in rows or x["split"] != "val":
                        raise ValueError("Ambiguous shard")
                    rows[k] = x
        sources[f.name] = h.hexdigest()
    if rows.keys() != wanted:
        raise ValueError("Missing validation shard")
    return rows, sources


def ratio(c):
    return (
        None
        if c.type == "seam_equal"
        else c.args["r" if c.type == "gather" else "r_max"]
    )


def lineage(c):
    m = c.meta
    if m.get("program_mismatch_unexplained"):
        return "mismatch"
    if m.get("intent_uncertain"):
        return "uncertain"
    return "unflagged"


def measure(ref, x, prior):
    if x["design_id"] != ref["design_id"] or x["id"] != ref["garment_id"]:
        raise ValueError("Different design")
    folder = Path(ref["images"][0]).parent
    if folder.name != ref["design_id"]:
        raise ValueError("Different specimen")
    path = folder / (folder.name + "_specification.json")
    buf = path.read_bytes()
    raw = load_garmentcode(json.loads(buf))
    p = Pattern.from_json(x["pattern"])
    graph = ConstraintGraph.from_json(x["constraints"])
    if geometry_text(p, graph, stitch_lengths=True) != ref["geometry_text"]:
        raise ValueError("Geometry replay failed")
    q, decoded = reference(ref)
    used = set()
    names = {k: _safe_name(k, used) for k in p.panels}

    def address(e):
        return names[e[0]], int(e[1])

    index = {(s.a, s.b): i for i, s in enumerate(q.stitches)}
    if not len(p.stitches) == len(raw.stitches) == len(q.stitches) == len(index):
        raise ValueError("Stitch inventory changed")
    results = []
    bad = []
    for j, (s, t) in enumerate(zip(p.stitches, raw.stitches, strict=True)):
        if (s.a, s.b) != (t.a, t.b):
            raise ValueError("Raw remapping mismatch")
        i = index[address(s.a), address(s.b)]
        c = graph.seam_relation_for_stitch(s.a, s.b)
        a, b = (tuple(c.args[k]) for k in ("a", "b"))
        u, v = address(a), address(b)
        d = decoded.seam_relation_for_stitch(u, v)
        if d.type != c.type or (tuple(d.args["a"]), tuple(d.args["b"])) != (u, v):
            raise ValueError("Changed relation or direction")
        r, f = ratio(c), ratio(d)
        if (None if r is None else round(r, RATIO_DECIMALS)) != f:
            raise ValueError("Different factor")

        def lengths(obj, e1, e2):
            return (obj.edge(e1).length(), obj.edge(e2).length())

        before = lengths(raw, a, b)
        saved = lengths(p, a, b)
        after = lengths(q, u, v)

        def error(pair, n, kind=c.type):
            return seam_line_residual(kind, *pair, n)

        values = (
            error(before, r),
            error(saved, r),
            error(saved, f),
            error(after, r),
            error(after, f),
        )
        if not all(map(math.isfinite, values)):
            raise ValueError("Invalid residual")
        if values[-1] > 3:
            bad.append([i, c.type, round(1000 * values[-1])])
        meta = c.meta
        pm = meta.get("program_mismatch_mm")
        drift = meta.get("edge_drift_mm")
        results.append(
            {
                "shard_index": j,
                "decoded_index": i,
                "rule": c.type,
                "class": lineage(c),
                "drift": int(drift is not None and float(drift) > 0.5),
                "program": int(pm is not None and abs(float(pm)) > 3),
                "unreported": int(pm is None),
                "changed": int(f != r),
                "spec_nm": round(
                    1e6 * max(abs(l - h) for l, h in zip(before, saved, strict=True))
                ),
                "shape_um": round(
                    1e3 * max(abs(l - h) for l, h in zip(saved, after, strict=True))
                ),
                "um": [round(1e3 * z) for z in values],
                "masks": [[int(z > limit) for z in values] for limit in LIMITS],
            }
        )
    if sorted(bad) != prior["violations"] or len(results) != prior["native"]["seams"]:
        raise ValueError("Native replay failed")
    return results, hashlib.sha256(buf).hexdigest()


def summarize(group, k):
    y = [s["masks"][k] for s in group]
    out = {key: sum(col) for key, col in zip(STAGES, zip(*y, strict=True), strict=True)}
    for j, m in enumerate(("spec", "shard", "factor", "shape")):
        out[m + "_new"] = sum(a[4] and not a[j] for a in y)
        out[m + "_gone"] = sum(a[j] and not a[4] for a in y)
    return out


def report(rows):
    table = []
    cases = []
    all_seams = [s for r in rows for s in r["seams"]]
    for k, limit in enumerate(LIMITS):
        base = {"support": "total", "n": len(rows), "limit": limit}
        for mode in (
            "all",
            "unflagged",
            "mismatch",
            "uncertain",
            "seam_equal",
            "gather",
            "ease",
        ):
            g = [s for s in all_seams if mode in ("all", s["class"], s["rule"])]
            if not g:
                continue
            table.append(
                {
                    **base,
                    "subset": mode,
                    "seams": len(g),
                    **summarize(g, k),
                    "changed": sum(s["changed"] for s in g),
                    "max_spec_nm": max(s["spec_nm"] for s in g),
                    "max_shape_um": max(s["shape_um"] for s in g),
                    **{
                        m + "_over": sum(s[m] * s["masks"][k][-1] for s in g)
                        for m in ("program", "drift", "unreported")
                    },
                }
            )
        flags = [
            {
                "masks": [
                    [
                        int(any(c))
                        for c in zip(*(s["masks"][k] for s in r["seams"]), strict=True)
                    ]
                ]
            }
            for r in rows
        ]
        cases.append({**base, **summarize(flags, 0)})
    return {"stages.csv": table, "designs.csv": cases}


def run(paired, refs, native, shards, out, first):
    m, h = inputs(native, "all", "audit_reference_tolerance")
    if not out.resolve().is_relative_to(Path.home().resolve()) or m["refs"] != digest(
        refs
    ):
        raise ValueError("Wrong study")
    study = cohort(paired, refs)
    selected = study[:8] if first else study
    data, sources = read_shards(shards, {r["garment_id"] for r in selected})
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "score_stitch_program",
                    "score_coupled_images",
                    "audit_reference_tolerance",
                )
            ),
            "core": {
                n: digest(Path(__file__).resolve().parents[1] / "sewable" / (n + ".py"))
                for n in (
                    "core/pattern",
                    "core/geometry",
                    "gen/schema",
                    "check/seamline",
                    "core/constraints",
                )
            },
            "shards": sources,
            "refs": digest(refs),
            "native": digest(native / "all/done.json"),
            "paired": digest(paired / "paired.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i, ref in enumerate(selected, 1):
        name = f"case_{i:03d}.json"
        prior = checked(native, h, i)
        seams, spec = measure(ref, data[ref["garment_id"]], prior)
        row = {
            "rank": i,
            "source": stamp,
            "input": h[name],
            "spec": spec,
            "seams": seams,
        }
        record_json(out / name, row)
        files[name] = digest(out / name)
        rows.append(row)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "native", "shards", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
