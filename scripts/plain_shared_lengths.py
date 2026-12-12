"""Apply the identical shared-length solver to the generator trained without relations."""

import argparse
import json
from pathlib import Path

from check_shared_success import check
from check_shared_success import summarize as summarize_stable
from predict_stitch_program import digest, read, record_json
from score_serial_plain import sources
from score_shared_lengths import replay
from score_shared_lengths import summarize as summarize_final
from seam_fragments import signature
from solve_shared_lengths import solve
from solve_shared_lengths import summarize as summarize_fixed
from summarize_visual_mates import write

from sewable.gen.stitch_program import compact


def bind(old, i, unseen, source):
    if old["rank"] != i or old["unseen"] != unseen or old["source"] != source:
        raise ValueError("Different plain control")
    # The common scoring interface expects one source under the key "program".
    # All geometry and correspondence entries come from the plain archive.
    return {
        "rank": i,
        "unseen": unseen,
        "legal": {"program": old["plain"]},
        "paths": {"legal_program_source": "plain", "plain": old["paths"]},
    }


def run(paired, refs, serial, grade, plain, baseline, out, mode, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home outputs only")
    cases, _, pairs, unseen = sources(paired, refs, serial, grade, plain)
    meta = read(baseline / "protocol.json")
    if (
        len(cases) != 500
        or meta["source"] != digest(plain / "done.json")
        or meta["control"] != digest(grade / "protocol.json")
        or meta["refs"] != digest(refs)
        or meta["code"] != digest(Path(__file__).with_name("score_serial_plain.py"))
        or meta["helpers"] != signature(meta["helpers"])
    ):
        raise ValueError("Unpaired sources")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "baseline": digest(baseline / "protocol.json"),
            "helpers": signature(
                (
                    "solve_shared_lengths",
                    "score_shared_lengths",
                    "check_shared_success",
                    "shared_lengths",
                    "guard_cut_geometry",
                    "score_serial_plain",
                    "solve_local_seam_graph",
                    "rematch_coupled_images",
                    "score_stitch_program",
                    "summarize_visual_mates",
                )
            ),
            "geometry": digest(Path("sewable/core/geometry.py")),
            "solver_budget_mm": 10,
            "input": "plain",
        },
    )
    root = out / mode
    root.mkdir(exist_ok=True)
    n = 8 if first else len(cases)
    part = "first" if first else "all"
    proof = digest(out / "protocol.json")
    if mode != "solve":
        seal = read(out / "solve" / part / "done.json")
        if seal["source"] != proof or len(seal["files"]) != n:
            raise ValueError("Unsealed solve")
    rows = []
    files = {}
    for i, (d, r) in enumerate(pairs[:n], 1):
        name = f"case_{i:03d}.json"
        c = bind(read(baseline / name), i, unseen[i - 1], digest(grade / name))
        path = root / name
        base = digest(baseline / name)
        stamp = base
        if mode != "solve":
            source = out / "solve" / name
            solved = read(source)
            stamp = digest(source)
            if solved["source"] != base or seal["files"][name] != stamp:
                raise ValueError("Wrong source")
        if not path.exists():
            if mode == "solve":
                row = solve(i, d, r, c)
            elif mode == "stable":
                row = check(i, d, c, solved, cases[i - 1])
            else:
                row = replay(i, d, c, solved, cases[i - 1])
            row["source"] = stamp
            record_json(path, json.loads(compact(row)))
        row = read(path)
        if row["rank"] != i or row["unseen"] != c["unseen"] or row["source"] != stamp:
            raise ValueError("Broken resume")
        row.pop("paths", None)
        row.pop("evidence", None)
        rows.append(row)
        files[name] = digest(path)
        if i % 20 == 0:
            print(mode, i, flush=True)
    dest = root / part
    dest.mkdir(exist_ok=True)
    if mode == "solve":
        table = summarize_fixed(rows)
    elif mode == "stable":
        table = summarize_stable(rows)
    else:
        table, effects = summarize_final(rows)
        write(dest / "contrasts.csv", effects)
    write(dest / "summary.csv", table)
    record_json(dest / "done.json", {"source": proof, "files": files})
    print("complete", mode, n, len(table), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "serial", "grade", "plain", "baseline", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("mode", choices=("solve", "stable", "score"))
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
