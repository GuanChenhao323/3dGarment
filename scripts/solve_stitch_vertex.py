"""Cross four blind vertex drawings with three bounded stitch policies, without references."""

import argparse
from collections import Counter
from pathlib import Path

from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from solve_joint_runs import solve

DRAW = ("prefix", "paired", "measured", "program")
RULES = ("equal", "measured", "program")


def crossed(row, solver=solve):
    result = {}
    for m in DRAW:
        d = row[m]
        if d["status"] != "ok":
            result[m] = {r: {"status": "generation_rejected"} for r in RULES}
            continue
        if d["geometry"]["stitches"] != row["prefix"]["geometry"]["stitches"]:
            raise ValueError("Changed stitch plan")
        z = solver(d["geometry"], row["rules"])
        if set(z) != set(RULES):
            raise ValueError("Missing control")
        result[m] = z
    return result


def run(pred, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    part = "first" if first else "all"
    protocol = read(pred / "protocol.json")
    stamp = digest(pred / "protocol.json")
    seal = read(pred / part / "done.json")
    n = 8 if first else 500
    if (
        protocol["small"]
        or protocol["code"]
        != digest(Path(__file__).with_name("predict_stitch_vertex.py"))
        or protocol["helpers"] != signature(protocol["helpers"])
        or seal["source"] != stamp
        or len(seal["files"]) != n
    ):
        raise ValueError("Changed vertex decoder")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "input": stamp,
            "helpers": signature(
                (
                    "solve_joint_runs",
                    "bounded_gathers",
                    "metric_policy_factorial",
                    "free_pair_readout",
                    "run_free_boundary",
                    "free_boundary_lengths",
                    "guard_cut_geometry",
                    "shared_lengths",
                    "score_stitch_program",
                )
            ),
        },
    )
    source = digest(out / "protocol.json")
    files = {}
    count = Counter()
    for i in range(1, n + 1):
        name = f"case_{i:03d}.json"
        if digest(pred / name) != seal["files"][name]:
            raise ValueError("Changed prediction")
        d = read(pred / name)
        if d["source"] != stamp or d["rank"] != i:
            raise ValueError("Unpaired geometry")
        path = out / name
        if not path.exists():
            record_json(
                path,
                {
                    "source": source,
                    "prediction": seal["files"][name],
                    "rank": i,
                    "paths": crossed(d),
                },
            )
        r = read(path)
        if (
            r["source"] != source
            or r["prediction"] != seal["files"][name]
            or r["rank"] != i
        ):
            raise ValueError("Stale solutions")
        count.update(r["paths"][m][k]["status"] for m in DRAW for k in RULES)
        files[name] = digest(path)
        if i % 25 == 0:
            print(i, flush=True)
    folder = out / part
    folder.mkdir(exist_ok=True)
    record_json(folder / "done.json", {"source": source, "files": files})
    print("complete", n, dict(count), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("pred", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
