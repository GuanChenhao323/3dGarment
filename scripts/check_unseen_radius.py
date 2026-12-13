"""Check feasibility of all fully matched candidates in the unseen nonmodal beam."""

import argparse
import csv
from pathlib import Path

from audit_unseen_beams import summarize
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import optimize, restore
from minimum_seam_radius import isolated
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact


def run(beam, out, first):
    part = "first" if first else "all"
    meta, files = inputs(beam, part, "audit_unseen_beams")
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta["helpers"],
                **signature(
                    (
                        "audit_unseen_beams",
                        "minimum_seam_radius",
                        "free_boundary_lengths",
                    )
                ),
            },
            "beam": digest(beam / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    sealed = {}
    totals = []
    for name in sorted(k for k in files if k.startswith("case_")):
        rank = int(name[5:8])
        row = checked(beam, files, rank)
        rows.append(row["paths"])
        evidence = {}
        for label, tr in row["proof"].items():
            proof = tr["proof"]
            if not proof["base"]["complete"]:
                continue
            p = parse_output(
                compact(row["drawings"][tr["draft"]]["geometry"]), "geometry"
            )[0]
            ops = proof["initial"]["ops"]
            sol = optimize(p, ops, turn=True, hard=True)
            if sol is not None:
                q = restore(p, sol)
                if any(residual(q, o) > 3.00001 for o in ops):
                    raise ValueError("Failed LP replay")
            a, b = isolated(p, ops)
            diag = proof["scores"]["measured"]
            stats = {
                "oracle_over": int(diag["over"] > 0),
                "cut": diag["t1_fail"],
                "unreachable": int(sol is None),
                "outside": int(sol is None or sol["radius"] > 10.00001),
                "isolated": int(bool(b)),
                "relaxed": int(bool(a)),
            }
            evidence[label] = {"stats": stats, "solution": sol, "blocked": [a, b]}
            totals.append(stats)
        if len(evidence) != sum(
            v["complete"] for block in row["paths"].values() for v in block
        ):
            raise ValueError("Omitted case")
        record_json(
            out / name,
            {"source": stamp, "rank": rank, "input": files[name], "results": evidence},
        )
        sealed[name] = digest(out / name)
    with (beam / part / "coverage.csv").open() as stream:
        if list(csv.DictReader(stream)) != [
            {k: str(v) for k, v in r.items()} for r in summarize(rows)
        ]:
            raise ValueError("Changed table")
    if len(rows) != (8 if first else 93):
        raise ValueError("Denominator")
    summary = {
        "support": "unseen_other",
        "method": "union",
        "n": len(rows),
        "complete_paths": len(totals),
        **{
            k: sum(v[k] for v in totals)
            for k in (
                "oracle_over",
                "cut",
                "unreachable",
                "outside",
                "isolated",
                "relaxed",
            )
        },
    }
    finish(out, part, sealed, {"radius.csv": [summary]})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("beam", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
