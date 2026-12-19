"""Complete the crossed development comparison after both independent grading passes."""

import argparse
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from continued_role_tables import tables
from draw_port_stream import checked
from paired_program_peers import archive
from predict_stitch_program import digest
from project_continued_roles import SPEC
from seam_fragments import signature
from symmetric_tables import MAIN
from verify_continued_roles import CONT

SYMMETRIC = "f91165b9f1fbe945c30e985e60751992f760d7190558afb554c38b1359beb4fc"
CHECK = "47eaafb0aa29f9933b5ff31ff64ab5b25efe3fd76c7bdf292fc924650d5472e3"


def combine(s, r):
    if r["input"][:3] != s["input"][:3] or r["direct"] != s["scores"]["G_direct"]:
        raise ValueError("Mismatched Geometry control")
    scores = {k: s["scores"][k + "_" + MAIN] for k in ("E", "G", "P")}
    if "reuse" in r:
        if (
            r["reuse"] not in ("same", "rejected")
            or (r["reuse"] == "rejected") != bool(scores["G"]["generation_rejected"])
            or "score" in r
        ):
            raise ValueError("Invalid reuse")
        scores["C"] = scores["G"]
    else:
        scores["C"] = r["score"]
    return {
        "unseen": s["unseen"],
        "scores": scores,
        "reason": r.get("reuse", "changed"),
    }


def run(root, first, published):
    sym = root / "symmetric"
    check = root / "continued_check"
    out = root / "continued_cross"
    m, si = inputs(sym, "all", "grade_symmetric_execution")
    n, ci = inputs(check, "all", "verify_continued_roles")
    if not (
        digest(sym / "all/done.json") == SYMMETRIC
        and digest(check / "all/done.json") == CHECK
        and m["refs"] == n["refs"]
        and n["sources"][0] == CONT
        and n["plan"] == digest(SPEC)
    ):
        raise ValueError("Different archives")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(SPEC),
        "sources": [SYMMETRIC, CHECK],
        "helpers": {
            **m["helpers"],
            **n["helpers"],
            **signature(
                (
                    "continued_role_tables",
                    "verify_continued_roles",
                    "grade_symmetric_execution",
                )
            ),
        },
    }
    if published:
        old, index = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, index, i) for i in range(1, 501)]
        if old != stamp or any(
            render(v) != p.read_bytes()
            for k, v in tables(rows).items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed summary")
        print("Verified continued reader tables")
        return

    def evaluate(i, name):
        return {
            "input": [si[name], ci[name]],
            **combine(checked(sym, si, i), checked(check, ci, i)),
        }

    rows = archive(out, stamp, first, evaluate, tables)
    part = "first" if first else "all"
    if not first:
        if Counter(r["reason"] for r in rows) != {
            "rejected": 26,
            "same": 222,
            "changed": 252,
        }:
            raise ValueError("Changed projection population")
        for p in sorted((out / part).glob("*.csv")):
            print(p.name, digest(p))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))
