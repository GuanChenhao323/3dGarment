"""Audit distinct source designs, duplicate shapes and propagation before scoring."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_projected_chords import PROJECTION
from marginal_draw import seal
from panel_chord_transfer import (
    DEVELOPMENT,
    FILES,
    answers,
    array,
    centered,
    combine,
    draft,
    locked,
    named,
    retrieve,
)
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from project_panel_chords import CANDIDATES
from seam_fragments import signature


def match(p, q, raw):
    exact = 0
    same = 0
    for k, v in p["candidates"].items():
        i, j = p["rank"], v["source"]
        key = [tuple(x) if x else None for x in p["rings"][k]]
        if (
            i == j
            or i not in raw
            or j not in raw
            or key != raw[i][0][k]
            or key != raw[j][0][k]
        ):
            raise ValueError("Different ring addresses")
        a, b = raw[i][1][k], raw[j][1][k]
        if combine(array(v["vertices"]["original"]), a, b) != v["vertices"]:
            raise ValueError("Could not reproduce mixture")
        exact += int(np.array_equal(a, b))
        same += int(np.allclose(centered(a), centered(b), atol=1e-8, rtol=0))
    n = len(p["candidates"])
    return {
        "rings": n,
        "equal_raw": exact,
        "equal_centered": same,
        "exposed": int(n > 0),
        "same_design_mixture": int(n > 0 and same == n),
        "shared_solve": int(n > 0 and q["owners"]["shift"] == q["owners"]["aligned"]),
    }


def propagation(orig, after, keys):
    changes = {}
    if set(orig) != set(after) or not keys <= orig.keys():
        raise ValueError("Lost panel")
    for k, x in orig.items():
        if x.shape != after[k].shape:
            raise ValueError("Changed vertices")
        changes[k] = float(np.abs(x - after[k]).sum(1).max())
    direct = [v for k, v in changes.items() if k in keys]
    indirect = [v for k, v in changes.items() if k not in keys]
    return {
        "panels": len(orig),
        "direct": sum(v > 1e-6 for v in direct),
        "indirect": sum(v > 1e-6 for v in indirect),
        "propagated": int(any(v > 1e-6 for v in indirect)),
        "indirect_over": sum(v > 10.000001 for v in indirect),
        "direct_over": sum(v > 10.000001 for v in direct),
    }


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Missing inputs")
    return {
        "panel_source_audit.csv": [
            {k: sum(r["stats"][k] for r in rows) for k in rows[0]["stats"]}
        ]
    }


def run(root, val, first, published):
    private(root)
    locked(val / "graded.json", DEVELOPMENT)
    cases, texts, _ = answers(val.parent / "paired", val, False)
    if len({r["design_id"] for r in cases}) != 500:
        raise ValueError("Duplicate design")
    raw = {
        i: s
        for i, text in enumerate(texts["program"], 1)
        if (s := draft(text)) is not None
    }
    sources = {
        **FILES,
        "panel_chord_transfer": "panel_chord_transfer",
        "project_panel_chords": "project_panel_chords",
    }
    src = {k: inputs(root / k, "all", v) for k, v in sources.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    if (
        h["panel_chord_transfer"] != CANDIDATES
        or h["project_panel_chords"] != PROJECTION
    ):
        raise ValueError("Wrong inputs")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "development": DEVELOPMENT,
        "helpers": signature(
            (
                *sources.values(),
                "grade_projected_chords",
                "project_stitch_addresses",
                "marginal_draw",
            )
        ),
    }
    out = root / "panel_source_audit"
    if published:
        meta, idx = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, idx, i) for i in range(1, 501)])
        if meta != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed audit")
        print("Verified source audit")
        return
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        *items, p, q = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if not (
            cases[i - 1]["design_id"] == p["design"]
            and q["candidate"] == sig["panel_chord_transfer"]
            and p["input"] == q["input"] == {k: sig[k] for k in FILES}
        ):
            raise ValueError("Case mismatch")
        stats = match(p, q, raw)
        names = items[1]["pred"]["program"]["selected"]
        original = retrieve(items, sig)
        _, x = named(original, names)
        owner = q["owners"]["aligned"]
        _, y = named(original if owner == "original" else q["entries"][owner], names)
        stats.update(propagation(x, y, set(p["candidates"])))
        rows.append({"rank": i, "input": sig, "stats": stats})
    seal(out, stamp, rows, first, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("val", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
