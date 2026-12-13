"""Round-trip every additional program approval, without selecting on correctness."""

import argparse
import json
from pathlib import Path

from audit_alterations import SOURCES, prepare
from audit_boundary_lengths import dependencies, errors, failed
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from relax_alteration import relax
from score_rule_recovery import materialize
from seam_fragments import signature
from shorten_one_edge import shorten
from verify_boundary_lengths import one

from sewable.gen.stitch_program import compact


def extra(r):
    return (
        r["status"] == "ok" and r["accept"]["program"] and not r["accept"]["original"]
    )


def recover(p, rules, r):
    op = rules["original"][r["stitch"]]
    a, b = map(tuple, op[1:3])
    target = (a, b)[r["side"]]
    if r["path"] == "initial":
        q, s = shorten(p, target, (b, a)[r["side"]])
    else:
        q, s = relax(p, target, r["delta"])
    if (
        q is None
        or tuple(r["ref"]) != target
        or r["xy"] != s["xy"]
        or r["motion"] != s["motion"]
    ):
        raise ValueError("Changed edit")
    return q


def measure(seq, selected, out):
    entries, tr = materialize(*seq[:7])
    _, p, rules = prepare(entries["separate"], *seq[7:])
    ops = tr["separate"]["ops"]
    records = []
    for r in selected:
        q = recover(p, rules, r)
        lines = {
            (name, i): e.length()
            for name, d in q.panels.items()
            for i, e in enumerate(d.edges)
        }
        bad = failed(errors(lines, ops))
        if bool(bad) != (r["gap"] > 3):
            raise ValueError("Untargeted error")
        records.append(
            {
                "stitch": r["stitch"],
                "side": r["side"],
                "feasible": r["feasible"],
                "path": r["path"],
                "values": one(q, rules["program"], bad, ops, out),
            }
        )
    return records


def report(rows):
    table = []
    for tag in ("all", "initial", "additional"):
        for score in (1, 0):
            for stage in ("metric", "mesh25", "mesh10"):
                seq = [
                    r["values"][stage]
                    for row in rows
                    for r in row
                    if tag in ("all", r["path"]) and r["feasible"] == score
                ]
                success = [s for s in seq if "failure" not in s]
                table.append(
                    {
                        "support": tag,
                        "feasible": score,
                        "stage": stage,
                        "requests": len(seq),
                        "failures": len(seq) - len(success),
                        "issues": sum(bool(r["issues"]) for r in success),
                        "warnings": sum(r["warnings"] for r in success),
                        "over": sum(bool(r["over"]) for r in success),
                        "new_bad_seams": sum(r["harmed"] for r in success),
                        "cleared_seams": sum(r["fixed"] for r in success),
                        "clean": sum(
                            not r["issues"] and not r["over"] for r in success
                        ),
                        "max_nm": max((r["max_nm"] for r in success), default=0),
                    }
                )
    return {"exports.csv": table}


def run(roots, base, dual, out, first):
    bm, bh = inputs(base, "all", "audit_alterations")
    dm, dh = inputs(dual, "all", "replay_alterations")
    locks = [inputs(d, "all", n)[1] for d, n in zip(roots, SOURCES, strict=True)]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or dm["source"] != digest(base / "all/done.json")
        or bm["inputs"] != [digest(d / "all/done.json") for d in roots]
    ):
        raise ValueError("Unpaired replay")
    meta = dependencies()
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            **meta,
            "code": digest(Path(__file__)),
            "helpers": {
                **meta["helpers"],
                **dm["helpers"],
                **signature(
                    (
                        "verify_boundary_lengths",
                        "trace_generated_assembly",
                        "audit_boundary_lengths",
                        "replay_alterations",
                    )
                ),
            },
            "dxf": digest(Path("sewable/compile/dxf.py")),
            "source": digest(dual / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "export_alterations")[1]
    files = {}
    rows = []
    for i in range(1, 501):
        f = f"case_{i:03d}.json"
        if f not in dh:
            continue
        data = checked(dual, dh, i)
        if data["input"] != bh[f] or checked(base, bh, i)["input"] != [
            h[f] for h in locks
        ]:
            raise ValueError("Changed replay")
        selected = [r for r in data["requests"] if extra(r)]
        if not selected:
            continue
        dest = out / f
        if not first and len(rows) < 3:
            item = checked(out, pilot, i)
        else:
            seq = [checked(d, h, i) for d, h in zip(roots, locks, strict=True)]
            item = {
                "rank": i,
                "source": stamp,
                "input": dh[f],
                "exports": measure(seq, selected, out),
            }
            record_json(dest, json.loads(compact(item)))
        if item["input"] != dh[f] or len(item["exports"]) != len(selected):
            raise ValueError("Missing export")
        rows.append(item["exports"])
        files[f] = digest(dest)
        print("designs", len(rows), "edits", sum(map(len, rows)), flush=True)
        if first and len(rows) == 3:
            break
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("roots", type=Path, nargs=len(SOURCES))
    for k in ("base", "dual", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
