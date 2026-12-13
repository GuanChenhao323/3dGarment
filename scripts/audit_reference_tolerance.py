"""Read native declarations at their original addresses without any assignment or projection."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_live_address import cohorts
from score_stitch_program import checked as checker
from score_stitch_program import reference
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.eval.sewability import t2_from_report

KINDS = ("seam_equal", "ease", "gather")
METRICS = ("t2", "verified", "exact_verified", "complete", "strict")


def native(p, graph):
    stats = {
        k: 0
        for k in (
            "over",
            "over_5",
            "over_10",
            "over_30",
            "reversed",
            "seams",
            *KINDS,
            *[k + "_over" for k in KINDS],
        )
    }
    violations = []
    for j, s in enumerate(p.stitches):
        c = graph.seam_relation_for_stitch(s.a, s.b)
        if c is None or c.type not in KINDS:
            raise ValueError("Missing native declaration")
        a = c.args
        op = [c.type, a["a"], a["b"]]
        if c.type != "seam_equal":
            op.append(a["r" if c.type == "gather" else "r_max"])
        x = residual(p, op)
        stats[c.type] += 1
        stats["seams"] += 1
        if x > 3:
            stats[c.type + "_over"] += 1
            stats["over"] += 1
            for t in (5, 10, 30):
                stats["over_" + str(t)] += int(x > t)
            stats["reversed"] += int(
                c.type != "seam_equal"
                and p.edge(tuple(op[1])).length() < p.edge(tuple(op[2])).length()
            )
            violations.append([j, c.type, round(1000 * x)])
    r, _, seen = checker(p, graph)
    if len(seen) != len(p.stitches):
        raise ValueError("Unchecked reference")
    stats["directed"] = int(not violations)
    stats["t2"] = int(t2_from_report(r))
    stats["cut"] = int(r["summary"]["T1"]["status"] != "fail")
    stats["t2_without_directed"] = stats["t2"] * (1 - stats["directed"])
    stats["directed_without_t2"] = stats["directed"] * (1 - stats["t2"])
    return stats, violations


def report(rows, first):
    native_table = []
    study = []
    for tag, v in [("pilot", rows)] if first else cohorts(rows):
        for subset, g in (("all", v), ("exact", [r for r in v if r["exact"]])):
            if not g:
                continue
            native_table.append(
                {
                    "support": tag,
                    "subset": subset,
                    "n": len(v),
                    "eligible": len(g),
                    **{k: sum(r["native"][k] for r in g) for k in g[0]["native"]},
                }
            )
        for ok in (0, 1):
            g = [r for r in v if r["native"]["directed"] == ok]
            if not g:
                continue
            values = {}
            for k in METRICS:
                diffs = [
                    r["scores"]["separate"][k] - r["scores"]["equal"][k] for r in g
                ]
                values["gain_" + k] = diffs.count(1)
                values["loss_" + k] = diffs.count(-1)
                for m in ("separate", "equal"):
                    values[m + "_" + k] = sum(r["scores"][m][k] for r in g)
            study.append(
                {
                    "support": tag,
                    "subset": "clean" if ok else "violated",
                    "n": len(v),
                    "eligible": len(g),
                    **values,
                }
            )
    return {"native.csv": native_table, "strata.csv": study}


def run(paired, refs, grade, audit, out, first):
    m, h = inputs(grade, "all", "grade_geometry_controls")
    a, ah = inputs(audit, "all", "audit_panel_permutations")
    if not out.resolve().is_relative_to(Path.home().resolve()) or not a["refs"] == m[
        "refs"
    ] == digest(refs):
        raise ValueError("Different study")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "grade_geometry_controls",
                    "audit_panel_permutations",
                    "score_stitch_program",
                    "score_coupled_images",
                    "solve_local_seam_graph",
                    "score_live_address",
                )
            ),
            "inputs": [digest(p / "all/done.json") for p in (grade, audit)],
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        g = checked(grade, h, i)
        b = checked(audit, ah, i)
        if g["input"][3] != b["input"][0]:
            raise ValueError("Different assignment")
        counts, bad = native(*reference(ref))
        exact = int("reference" in b)
        row = {
            "source": stamp,
            "rank": i,
            "input": [h[f], ah[f]],
            "native": counts,
            "violations": bad,
            "exact": exact,
            "scores": {
                k: {j: g["scores"][k][j] for j in METRICS}
                for k in ("separate", "equal")
            },
            **{k: g[k] for k in ("unseen", "population", "novel")},
        }
        if exact:
            row["self_directed"] = b["reference"]["summary"]["directed"]
        record_json(out / f, row)
        files[f] = digest(out / f)
        rows.append(row)
    finish(out, "first" if first else "all", files, report(rows, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "grade", "audit", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
