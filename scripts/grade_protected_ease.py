"""Join sealed blind acceptance decisions to their two previously graded endpoints."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_completed_pairs import ARMS
from draw_port_stream import checked
from grade_direct_control import aggregate
from grade_port_stream import FIELDS
from grade_selected_ease import EXTRA
from predict_stitch_program import digest, record_json
from score_live_address import cohorts
from seam_fragments import signature


def report(rows):
    table = []
    for tag, group in cohorts(rows):
        for m in ARMS:
            seq = [r[m]["score"] for r in group]
            effects = {}
            for c in ("zero", "gate"):
                for k in ("verified", "t2", "exact_verified"):
                    diff = [r[m]["score"][k] - r[m][c][k] for r in group]
                    effects[k + "_gain_" + c] = diff.count(1)
                    effects[k + "_loss_" + c] = diff.count(-1)
            table.append(
                {
                    "support": tag,
                    "method": m,
                    "n": len(group),
                    "reverted": sum(r[m]["veto"] for r in group),
                    "crossed": sum(r[m]["crossed"] for r in group),
                    **aggregate(seq, FIELDS + EXTRA),
                    **effects,
                }
            )
    return table


def run(veto, grade, out, first):
    part = "first" if first else "all"
    args = [(veto, "protect_selected_ease"), (grade, "grade_selected_ease")]
    meta, files = zip(*(inputs(z, part, m) for z, m in args), strict=True)
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[0]["selected"] != meta[1]["inputs"][4]
    ):
        raise ValueError("Wrong sources")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[0]["helpers"],
                **meta[1]["helpers"],
                **signature(tuple(m for _, m in args)),
            },
            "inputs": [digest(z / "protocol.json") for z, _ in args],
        },
    )
    stamp = digest(out / "protocol.json")
    sealed = {}
    rows = []
    for i in range(1, 9 if first else 501):
        f = out / f"case_{i:03d}.json"
        a, b = [checked(z, h, i) for (z, _), h in zip(args, files, strict=True)]
        if a["input"] != [b["input"][j] for j in (0, 1, 4)]:
            raise ValueError("Changed arms")
        row = {
            "rank": i,
            "source": stamp,
            "input": [h[f.name] for h in files],
            **{k: b[k] for k in ("unseen", "population", "novel")},
        }
        for m in ARMS:
            decision = a["decisions"][m]
            count = len(decision["crossed"])
            k = "zero" if count else "gate"
            if decision["policy"] != k:
                raise ValueError("Wrong selection")
            endpoints = {v: b["values"][m + "_" + v] for v in ("zero", "gate")}
            row[m] = {
                **endpoints,
                "score": endpoints[k],
                "crossed": count,
                "veto": int(bool(count)),
            }
        record_json(f, row)
        rows.append(row)
        sealed[f.name] = digest(f)
    finish(out, part, sealed, {"summary.csv": report(rows)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("veto", "grade", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
