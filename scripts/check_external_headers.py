"""Read declared counts before the first generated panel, including rejected outputs."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from decode_paired_development import BATCH, checked_batch
from direct_gather_mode import finish
from draw_external_fronts import FAMILIES
from draw_port_stream import checked
from grade_external_8b import SIZE
from predict_stitch_program import batches, digest, read, record_json
from seam_fragments import signature
from select_by_draft import ARMS
from stitch_prefix import MATCH


def classify(raw, stat, score):
    m = MATCH["head"].match(raw)
    a, b = map(int, m.groups()) if m else (0, 0)
    passed = score["scored"]
    if passed and (not stat["complete"] or (a, b) != (score["panels"], score["links"])):
        raise ValueError("Header drift")
    if passed + score["generation_rejected"] != 1:
        raise ValueError("Expected raw candidate")
    right = a == score["gt_panels"]
    exact = right and b == score["gt_links"]
    return {
        "header": int(bool(m)),
        "two": int(a == 2),
        "two_two": int(a == 2 and b == 2),
        "correct_panels": int(right),
        "correct_both": int(exact),
        "under": int(0 < a < score["gt_panels"]),
        "over": int(a > score["gt_panels"]),
        "scored": passed,
        "dead": int(stat["dead_end"]),
        "truncated": int(not stat["complete"] and not stat["dead_end"]),
        "invalid_complete": int(stat["complete"] and not passed),
        "rejected_two": int(not passed and a == 2),
        "rejected_correct": int(not passed and exact),
        "scored_correct": int(passed and exact),
    }


def run(root, first):
    out = root / "headers"
    if not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Private archive")
    m, files = inputs(root / "fidelity", "all", "grade_external_8b")
    if m["projected"] != digest(root / "projected.json") or read(
        root / "projected.json"
    )["decoded"] != digest(root / "decoded.json"):
        raise ValueError("Wrong evaluation")
    src = read(root / "decoded.json")
    if digest(root / "inputs.json") != read(root / "plan.json")["inputs"]:
        raise ValueError("Wrong cohort")
    cases = read(root / "inputs.json")["cases"]
    if len(cases) != SIZE:
        raise ValueError("Wrong size")
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "grade": digest(root / "fidelity/all/done.json"),
            "raw": digest(root / "decoded.json"),
            "helpers": signature(
                (
                    "grade_external_8b",
                    "decode_paired_development",
                    "stitch_prefix",
                    "predict_stitch_program",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "check_external_headers")[1]
    rows = []
    saved = {}
    for j, group in enumerate(batches(cases[: BATCH if first else SIZE], BATCH)):
        both = {}
        for arm in ARMS:
            file = root / arm / f"batch_{group[0]['rank']:04d}.json"
            if digest(file) != src["batches"][arm][j]:
                raise ValueError("Different raw output")
            both[arm] = read(file)
            checked_batch(group, arm, both[arm])
        for pos, case in enumerate(group):
            i = case["rank"]
            name = f"case_{i:03d}.json"
            path = root / "fidelity" / name
            s = read(path)
            if (
                digest(path) != files[name]
                or s["rank"] != i
                or s["family"] != FAMILIES[(i - 1) % len(FAMILIES)]
            ):
                raise ValueError("Changed score")
            row = {
                "rank": i,
                "source": stamp,
                "family": s["family"],
                "input": files[name],
            }
            for arm, r in both.items():
                row[arm] = classify(
                    r["raw"][pos], r["diagnostics"][pos], s["results"][arm + "_raw"]
                )
            if pilot and j == 0 and checked(out, pilot, i) != row:
                raise ValueError("Pilot drift")
            record_json(out / name, row)
            saved[name] = digest(out / name)
            rows.append(row)
    summary = []
    for f in ("all", *FAMILIES):
        g = [r for r in rows if f in ("all", r["family"])]
        for arm in ARMS:
            summary.append(
                dict(
                    support=f,
                    method=arm,
                    n=len(g),
                    **{k: sum(v[arm][k] for v in g) for k in rows[0][arm]},
                )
            )
    finish(out, "first" if first else "all", saved, {"scores.csv": summary})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
