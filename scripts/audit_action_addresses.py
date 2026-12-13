"""Isolate source residuals, geometry errors and panel assignment on a supplied action stream."""

import argparse
import json
from pathlib import Path

from anonymous_pattern import supervision
from audit_direct_feasibility import solve
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from minimum_seam_radius import isolated
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from score_stitch_vertex import compare
from seam_fragments import signature
from stitch_topology import structure

from sewable.eval.metrics import stitch_f1
from sewable.gen.stitch_program import compact, expand
from sewable.gen.train import target_of


def difference(src, drawn, n):
    if not src | drawn <= set(range(n)):
        raise ValueError("Unknown seam")
    return {
        "seams": n,
        "source_over": len(src),
        "drawn_over": len(drawn),
        "introduced": len(drawn - src),
        "removed": len(src - drawn),
        "shared": len(src & drawn),
    }


def diagnose(obj, row):
    g, _, _, _, _, order, codes = supervision(obj)
    ops = expand(g, [codes[j] for j in order])
    source = parse_output(compact(g), "geometry")[0]
    bad = compare(source, ops)
    ref, witness = solve(source, ops)
    if not bad and not ref["feasible"]:
        raise ValueError("Origin is a witness")
    stats = {
        "source_clean": int(not bad),
        "source_feasible": ref["feasible"],
        "source_cut_witness": ref["cut"],
        "valid": row["given"]["valid"],
        "all_source_seams": len(ops),
        "all_source_over": len(bad),
    }
    if not stats["valid"]:
        return stats, {"witness": witness}
    raw = row["entry"]["drawing"]["geometry"]
    if structure(raw) != structure(g):
        raise ValueError("Different addresses")
    drawn = parse_output(compact(raw), "geometry")[0]
    wrong = compare(drawn, ops)
    loose, rigid = isolated(drawn, ops)
    bound = row["direct"]["address"]
    if (bound and rigid) or (not bound and not wrong):
        raise ValueError("Inconsistent bound")
    pairs = [(p, p, 0.0) for p in source.panels]
    fixed = stitch_f1(drawn, source, matching={"pairs": pairs})
    if not len(ops) == fixed["n_pred"] == fixed["n_gt"] > 0:
        raise ValueError("Changed count")
    initial = row["replay"]["raw"]
    panel = int(fixed["tp"] == len(ops))
    stats.update(difference(bad, wrong, len(ops)))
    stats.update(
        address=bound,
        clean_address=row["direct"]["clean"],
        joint=row["direct"]["joint"],
        paired_loss=int(bool(ref["feasible"] and not bound)),
        paired_gain=int(bool(bound and not ref["feasible"])),
        chord=int(bool(loose)),
        direction=int(bool(rigid and not loose)),
        closure=int(not (bound or rigid)),
        rematched=initial["complete"],
        fixed_panel=panel,
        rematched_f1=initial["f1_ppm"],
        fixed_panel_f1=round(1e6 * fixed["f1"]),
        panel_gain=int(panel > initial["complete"]),
        panel_loss=int(panel < initial["complete"]),
        feasible_unmatched=int(bound and not initial["complete"]),
        clean_source_lost=int(not bad and not bound),
        blocked_new=int(any(k not in bad for k in rigid)),
    )
    return stats, {
        "witness": witness,
        "source_bad": sorted(bad),
        "drawn_bad": sorted(wrong),
        "loose": loose,
        "rigid": rigid,
    }


def summary(rows):
    result = []
    keys = sorted({k for r in rows for k in r["stats"]})
    for tag, group in (
        ("unseen", rows),
        ("new_order", [r for r in rows if r["novel"]]),
    ):
        for key, h in (
            ("all", group),
            ("other", [r for r in group if r["population"] == "other"]),
        ):
            if not h:
                continue
            a = {k: sum(r["stats"].get(k, 0) for r in h) for k in keys}
            if a["valid"]:
                for k in ("fixed_panel_f1", "rematched_f1"):
                    a[k] = round(a[k] / len(h))
                if (
                    a["address"] + a["chord"] + a["direction"] + a["closure"]
                    != a["valid"]
                ):
                    raise ValueError("Lost drawing")
            result.append(
                {"support": tag, "n": len(group), "subset": key, "cases": len(h), **a}
            )
    return result


def run(paired, replay, out, first):
    part = "first" if first else "all"
    meta, files = inputs(replay, part, "replay_unseen_actions")
    src = paired / "program.val.jsonl"
    n = 8 if first else 111
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta["program"] != digest(src)
        or sum(k.endswith(".json") for k in files) != n
    ):
        raise ValueError("Wrong split")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta["helpers"],
                **signature(
                    (
                        "audit_direct_feasibility",
                        "replay_unseen_actions",
                        "score_stitch_vertex",
                        "score_stitch_program",
                    )
                ),
            },
            "metrics": digest(Path("sewable/eval/metrics.py")),
            "input": digest(replay / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / ("input_" + part + ".json"),
        {"source": stamp, "replay": digest(replay / part / "done.json")},
    )
    rows = []
    dst = {}
    for i, item in enumerate(records(src), 1):
        f = out / f"case_{i:03d}.json"
        if f.name not in files:
            continue
        old = checked(replay, files, i)
        if item["split"] != "val":
            raise ValueError("Invalid split")
        stats, detail = diagnose(json.loads(target_of(item)), old)
        row = {
            "source": stamp,
            "input": files[f.name],
            "rank": i,
            "stats": stats,
            "novel": old["novel"],
            "population": old["population"],
        }
        record_json(f, {**row, **detail})
        rows.append(row)
        dst[f.name] = digest(f)
    if len(rows) != n:
        raise ValueError("Lost case")
    finish(out, part, dst, {"summary.csv": summary(rows)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "replay", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
