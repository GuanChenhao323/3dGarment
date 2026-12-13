"""Localize lost exact topologies and rule effects with reference-defined subgroups."""

import argparse
import json
from pathlib import Path

from anonymous_pattern import supervision
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from direct_gather_mode import family, finish
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from solve_shared_lengths import groups
from verify_part_aux import RULES, SLOTS

from sewable.gen.stitch_program import expand
from sewable.gen.train import target_of

ARMS = {"sum": "plain", "mean": "both"}


def change(a, b):
    if a["exact"] == b["exact"]:
        return "retained" if a["exact"] else "neither"
    direction = "gain" if b["exact"] else "loss"
    miss = a if b["exact"] else b
    if not miss["valid"]:
        stage = "reject"
    elif not miss["degrees"]:
        stage = "degree"
    elif not miss["oriented"]:
        stage = "order"
    elif not miss["collapsed"]:
        stage = "gap"
    else:
        stage = "split"
    return direction + "_" + stage


def outcome(record, struct):
    if any(
        record["exact"][slot] != struct[m]["mean"]["exact"] for slot, m in ARMS.items()
    ):
        raise ValueError("Wrong topology")
    out = {}
    for slot, m in ARMS.items():
        s = record["scores"][slot]
        stats = {}
        for k in RULES:
            a = s[k]
            stats[k] = {
                q: a[q]
                for q in (
                    "valid",
                    "complete",
                    "matched",
                    "over",
                    "fixed",
                    "harmed",
                    "t2",
                    "verified",
                    "exact_verified",
                    "iou_ppm",
                    "f1_ppm",
                )
            }
        out[m] = stats
    return out


def summarize(rows):
    tables = {}
    for k in ("family", "transition"):
        summary = []
        for tag, pool in groups(rows):
            for name in sorted({r[k] for r in pool}):
                g = [r for r in pool if r[k] == name]
                for m in ARMS.values():
                    for rule in RULES:
                        v = [r["scores"][m][rule] for r in g]
                        now = [a["verified"] for a in v]
                        earlier = [
                            r["scores"][m]["program_fixed"]["verified"] for r in g
                        ]
                        base = [r["scores"][m]["equal"]["verified"] for r in g]
                        summary.append(
                            {
                                "n": len(pool),
                                "support": tag,
                                "subset": name,
                                "method": m,
                                "policy": rule,
                                "cases": len(g),
                                **{j: sum(t[j] for t in v) for j in v[0]},
                                "gain_fixed": sum(
                                    a > b for a, b in zip(now, earlier, strict=True)
                                ),
                                "loss_fixed": sum(
                                    a < b for a, b in zip(now, earlier, strict=True)
                                ),
                                "gain_equal": sum(
                                    a > b for a, b in zip(now, base, strict=True)
                                ),
                                "loss_equal": sum(
                                    a < b for a, b in zip(now, base, strict=True)
                                ),
                            }
                        )
        tables[k + ".csv"] = summary
    return tables


def run(paired, probe, topology, grade, out, first):
    n = 8 if first else 500
    part = "first" if first else "all"
    tm, tf = inputs(topology, "all", "score_part_aux")
    gm, gf = inputs(grade, part, "verify_part_aux")
    pf = sealed(probe, "all")
    f = paired / "program.val.jsonl"
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or gm["slots"] != SLOTS
        or gm["top"] != digest(topology / "protocol.json")
        or tm["probe"] != digest(probe / "protocol.json")
        or read(grade / ("input_" + part + ".json"))["top"]
        != digest(topology / part / "done.json")
        or digest(f) != read(paired / "paired.json")["val"]["program"]["sha256"]
    ):
        raise ValueError("Wrong comparison")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "anonymous_pattern",
                    "grade_stitch_vertex",
                    "draw_port_stream",
                    "compare_vertex_transfer",
                    "direct_gather_mode",
                    "audit_stitch_novelty",
                    "verify_part_aux",
                    "solve_shared_lengths",
                )
            ),
            "program": digest(f),
            "top": digest(topology / "all/done.json"),
            "input": digest(grade / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / ("input_" + part + ".json"),
        {"input": digest(grade / part / "done.json"), "source": stamp},
    )
    refs = list(records(f))
    if len(refs) != 500:
        raise ValueError("Lost references")
    rows = []
    files = {}
    for i, item in enumerate(refs[:n], 1):
        t = checked(topology, tf, i)
        g = checked(grade, gf, i)
        obj = json.loads(target_of(item))
        if (
            item["split"] != "val"
            or supervision(obj)[1] != checked(probe, pf, i)["actions"]["all"]
            or t["unseen"] != g["unseen"]
        ):
            raise ValueError("Invalid reference")
        codes = obj.pop("relations")
        ops = expand(obj, codes)
        dst = out / f"case_{i:03d}.json"
        row = {
            "rank": i,
            "source": stamp,
            "input": gf[dst.name],
            "unseen": t["unseen"],
            "family": family(ops),
            "transition": change(t["plain"]["mean"], t["both"]["mean"]),
            "scores": outcome(g, t),
        }
        record_json(dst, row)
        files[dst.name] = digest(dst)
        rows.append(row)
    finish(out, part, files, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "probe", "topology", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
