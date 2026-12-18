"""Replay both final drawings against the same complete set of reference operations."""

import argparse
from pathlib import Path

from audit_edge_assignment import classify
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from edge_assignment_gap import inspect
from free_boundary_lengths import restore
from grade_projected_chords import (
    FILES,
    METHODS,
    PROJECTION,
    cohort,
    reference,
    retrieve,
)
from grade_redraw import BASE
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_stitch_program import parse_output
from score_stitch_vertex import compare
from seam_fragments import signature

from sewable.gen.stitch_program import compact

SOURCES = {
    **FILES,
    "project_panel_chords": "project_panel_chords",
    "projected_chord_grade": "grade_projected_chords",
    "single_draft_grade": "grade_single_draft",
    "typed_construction_grade": "grade_typed_construction",
}
LOCK = "68bd54d034cd76cf97e205449a92632e62bbadb0b1dcc35efc4658b42f55209f"


def inspect_pair(good, bad, proof, a, b, gt):
    p, q = [
        parse_output(compact(v["drawing"]["geometry"]), "geometry")[0]
        for v in (good, bad)
    ]
    if not (
        a["complete"]
        and not b["complete"]
        and b["incidence"]
        and good["drawing"]["geometry"]["stitches"]
        == bad["drawing"]["geometry"]["stitches"]
        and good["rules"] == bad["rules"]
    ):
        raise ValueError("Wrong pair")
    where = classify(b, inspect(q, gt))
    ops = proof["initial"]["ops"]
    u = restore(p, **good["solution"]["step"])
    v = restore(q, **bad["solution"]["step"])
    x, y = compare(u, ops), compare(v, ops)
    if (
        len(ops) != a["matched"]
        or sorted(x) != proof["final"]["over"]
        or len(x) != a["over"]
    ):
        raise ValueError("Wrong directed comparison")
    return {
        **{k: int(k == where) for k in ("panel", "edge", "limited", "tied")},
        "verified": a["verified"],
        "cut": b["t1_fail"],
        "verified_residual": int(a["verified"] and bool(y)),
        "complete_clean": int(not x),
        "incomplete_clean": int(not y),
        "bad_complete": len(x),
        "bad_incomplete": len(y),
        "only_complete": len(x - y),
        "only_incomplete": len(y - x),
    }


def audit(data, sig, ref):
    *items, p, v, g, t = data
    if not (
        items[0]["design"] == ref["design_id"]
        and all(
            v["input"][k] == sig[k]
            for k in (*FILES, "project_panel_chords", "single_draft_grade")
        )
        and g["input"]["typed_construction_grade"] == sig["typed_construction_grade"]
    ):
        raise ValueError("Different sources")
    scores = v["scores"]
    z = scores["original"]
    if not all(r["valid"] for r in scores.values()):
        raise ValueError("Unexpected rejection")
    result = {}
    for m in METHODS[1:]:
        s = scores[m]
        if s["complete"] == z["complete"]:
            continue
        gt, _ = reference(ref)
        orig = retrieve(items, sig)
        k = p["owners"][m]
        new = p["entries"][k]
        if z["complete"]:
            proof = g["proof"]["program"]
            if proof.get("owner") == "joint":
                proof = t["proof"]["separate"]
            result[m] = {"event": "loss", **inspect_pair(orig, new, proof, z, s, gt)}
        else:
            result[m] = {
                "event": "gain",
                **inspect_pair(new, orig, v["proof"][k], s, z, gt),
            }
    return result


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Missing designs")
    out = []
    for m in METHODS[1:]:
        for e in ("gain", "loss"):
            group = [
                r["stats"][m] for r in rows if r["stats"].get(m, {}).get("event") == e
            ]
            d = {k: sum(r[k] for r in group) for k in group[0] if k != "event"}
            out.append({"method": m, "event": e, "n": len(group), **d})
    return {"projected_chord_addresses.csv": out}


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    meta = src["projected_chord_grade"][0]
    if not (
        h["projected_chord_grade"] == LOCK
        and h["typed_construction_grade"] == BASE
        and h["project_panel_chords"] == PROJECTION
        and all(
            meta["sources"][k] == h[k]
            for k in (*FILES, "project_panel_chords", "single_draft_grade")
        )
        and meta["refs"] == digest(refs)
        and src["single_draft_projection"][0]["paired"]
        == digest(paired / "paired.json")
    ):
        raise ValueError("Changed archive")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "helpers": signature(
            (
                *SOURCES.values(),
                "edge_assignment_gap",
                "audit_edge_assignment",
                "free_boundary_lengths",
                "score_stitch_vertex",
                "marginal_draw",
            )
        ),
    }
    out = root / "projected_chord_addresses"
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, idx, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Different totals")
        print("Verified common-address comparison")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        data = [checked(root / k, f, i) for k, (_, f) in src.items()]
        stats = audit(data, sig, truth[i - 1])
        rows.append({"rank": i, "input": sig, "stats": stats})
    seal(out, stamp, rows, first, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
