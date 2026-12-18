"""Decide on original versus redrawn panels before reading any reference grade."""

import argparse
from pathlib import Path

from close_program_balance import restore
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from paired_program_peers import DEVELOPMENT, archive, locked
from predict_edge_balance import METHODS
from predict_stitch_program import digest
from project_stitch_addresses import answers
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.check.config import CheckConfig
from sewable.check.report import Report
from sewable.check.t1_cut import check_t1

CLOSED = "a3924276bb8af1ab95c3875fd38466eaa35865b355272ff209f03c10c62dc391"
PLAN = Path("docs/program-closure-fallback.md")


def inspect(q, ops):
    rep = Report(q.name)
    check_t1(q, rep, CheckConfig())
    fail = sorted({x["check"] for x in rep.to_json()["items"] if x["status"] == "fail"})
    return {
        "failed": fail,
        "own": int(bool(ops) and all(residual(q, x) <= 3 for x in ops)),
    }


def choose(base, z):
    usable = not z["failed"]
    return {
        "cut_only": int(usable),
        "strict": int(
            usable and z["own"] and (bool(base["failed"]) or not base["own"])
        ),
    }


def run(val, root, first):
    locked(val / "graded.json", DEVELOPMENT)
    src = root / "edge_balance/closure"
    meta, idx = inputs(src, "all", "close_program_balance")
    if digest(src / "all/done.json") != CLOSED:
        raise ValueError("Changed archive")
    _, texts, _ = answers(val.parent / "paired", val, False)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "pred": CLOSED,
        "plan": digest(PLAN),
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "close_program_balance",
                    "solve_local_seam_graph",
                    "score_stitch_program",
                )
            ),
        },
        "cut": {
            k: digest(Path("sewable/check") / (k + ".py"))
            for k in ("t1_cut", "config", "report")
        },
    }

    def evaluate(i, name):
        r = checked(src, idx, i)
        d = r["drawings"]
        flags = {}
        try:
            p, ops, err = parse_output(texts["program"][i - 1], "program")
        except ERRORS:
            p = None
        if p is not None:
            if err or ops is None or set(d) != set(METHODS):
                raise ValueError("Changed input")
            for m in METHODS:
                if d[m]["status"] != "ok":
                    raise ValueError("Unexpected construction failure")
                q = p if m == "raw" else restore(p, d[m]["vertices"])
                flags[m] = inspect(q, ops)
            for m in METHODS:
                flags[m].update(
                    choose(flags["raw"], flags[m])
                    if m != "raw"
                    else {"cut_only": 0, "strict": 0}
                )
        elif d:
            raise ValueError("Changed rejection")
        return {"input": idx[name], "flags": flags}

    archive(src / "fallback", stamp, first, evaluate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("val", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
