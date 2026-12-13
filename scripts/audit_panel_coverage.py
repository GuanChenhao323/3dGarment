"""Separate missing positions, assignment errors and selection on the same beam."""

import argparse
from pathlib import Path

from audit_prefix_addresses import analyze, shape
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from solve_shared_lengths import groups
from train_joint_assignment import strip


def breakdown(block, stats, detail, t):
    a = stats["any"]
    picked = stats["mean"]["exact"]
    hits = [p for p in block["beam"] if p["actions"] == strip(t)]
    if len(hits) > 1 or len(hits) != detail["any"]["class_match"]:
        raise ValueError("Bad class path")
    if not 0 <= picked <= a["exact"] <= a["rings"] <= a["degrees"] <= a["valid"] <= 1:
        raise ValueError("Not nested")
    direct = analyze(hits[0]["joint"], t, shape(t))["exact"] if hits else 0
    if direct > a["exact"] or len(hits) > a["rings"]:
        raise ValueError("Invalid class result")
    return {
        "rejected": 1 - a["valid"],
        "degree_miss": a["valid"] - a["degrees"],
        "ring_miss": a["degrees"] - a["rings"],
        "assignment_gap": a["rings"] - a["exact"],
        "selection_gap": a["exact"] - picked,
        "selected": picked,
        "class_found": len(hits),
        "class_exact": direct,
        "class_failed_no_exact": len(hits) * (1 - a["exact"]),
        "other_exact": a["exact"] - direct,
        "any_oriented": a["oriented"],
    }


def table(rows):
    data = []
    for tag, g in [*groups(rows), ("new_order", [r for r in rows if r["novel"]])]:
        if not g:
            continue
        for arm in g[0]["arms"]:
            v = [r["arms"][arm] for r in g]
            data.append(
                {
                    "n": len(g),
                    "support": tag,
                    "method": arm,
                    **{k: sum(t[k] for t in v) for k in v[0]},
                }
            )
    return {"coverage.csv": data}


def run(pred, grade, unique, control, probe, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    part = "first" if first else "all"
    n = 8 if first else 500
    a, b = inputs(grade, "all", "score_panel_sequence")
    c, d = inputs(control, "all", "score_unique_panel")
    if not a["probe"] == c["probe"] == digest(probe / "protocol.json") or c[
        "previous"
    ] != digest(grade / "all/done.json"):
        raise ValueError("Wrong archives")
    cases = sealed(probe, "all")
    pairs = []
    for path, root, cfg, files, modes in (
        (pred, grade, a, b, ("edge", "mixed")),
        (unique, control, c, d, ("unique", "closed")),
    ):
        if cfg["pred"] != digest(path / "protocol.json") or read(
            root / "input_all.json"
        )["pred"] != digest(path / "all/done.json"):
            raise ValueError("Changed input")
        pairs.append((path, sealed(path, "all"), root, files, modes))
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "audit_prefix_addresses",
                    "score_anonymous_beam",
                    "train_joint_assignment",
                    "score_prefix_beam",
                    "direct_gather_mode",
                    "compare_vertex_transfer",
                    "draw_port_stream",
                    "solve_shared_lengths",
                    "stitch_topology",
                )
            ),
            "inputs": [
                digest(k / "all/done.json")
                for k in (pred, grade, unique, control, probe)
            ],
        },
    )
    stamp = digest(out / "protocol.json")
    seals = {}
    rows = []
    for i in range(1, n + 1):
        f = out / f"case_{i:03d}.json"
        old = checked(probe, cases, i)
        row = {
            "rank": i,
            "source": stamp,
            "unseen": old["unseen"],
            "novel": old["novel"],
            "arms": {},
        }
        for p, pf, g, gf, modes in pairs:
            s = checked(g, gf, i)
            if s["input"] != pf[f.name] or any(
                s[k] != row[k] for k in ("unseen", "novel")
            ):
                raise ValueError("Unpaired inputs")
            r = checked(p, pf, i)
            for m in modes:
                row["arms"][m] = breakdown(
                    r[m], s[m], s["detail"][m], old["actions"]["all"]
                )
        record_json(f, row)
        seals[f.name] = digest(f)
        rows.append(row)
    finish(out, part, seals, table(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("pred", "grade", "unique", "control", "probe", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
