"""Seal formula-matched candidates and both selectors without scoring against references."""

import argparse
from pathlib import Path

from close_program_balance import draw, restore
from compare_vertex_transfer import inputs
from direct_balance_controls import index
from draw_port_stream import checked
from grade_closure_fallback import PICKED
from grade_direct_balance import DIRECT
from grade_edge_balance import PRED
from paired_program_peers import DEVELOPMENT, archive, locked
from predict_stitch_program import digest
from project_stitch_addresses import answers
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from select_closure_fallback import CLOSED, choose, inspect
from solve_local_seam_graph import residual

PLAN = Path("docs/strict-direct-sources.md")
SOURCES = ("emitted", "equal", "procedure", "shift", "ease_floor")
SELECTORS = ("own", "common")


def declarations(items, m):
    return [v["variants"][m]["op"] for v in items.values()]


def satisfies(p, ops):
    return int(bool(ops) and all(residual(p, x) <= 3 for x in ops))


def alternatives(p, ops, old, flags, items, raw):
    if index(ops) != index(declarations(items, "emitted")) or set(items) != set(raw):
        raise ValueError("Changed instructions")
    drawings = {}
    decisions = {}
    cache = {}
    for m in SOURCES:
        policy = declarations(items, m)
        key = tuple(tuple(items[k]["variants"][m]["lengths"]) for k in sorted(items))
        first = {**flags["raw"], "own": satisfies(p, policy)}
        if m == "emitted" and first != flags["raw"]:
            raise ValueError("Raw changed")
        if key not in cache:
            if m == "emitted":
                d = old["direct"]
                if any(
                    items[k]["variants"][m]["lengths"] != raw[k]["lengths"]["direct"]
                    for k in items
                ):
                    raise ValueError("Changed formula")
                q = restore(p, d["vertices"])
                checks = flags["direct"]
                if satisfies(q, ops) != checks["own"]:
                    raise ValueError("Replay failed")
            else:
                arg = {
                    k: {
                        "lengths": {
                            "raw": raw[k]["lengths"]["raw"],
                            m: v["variants"][m]["lengths"],
                        }
                    }
                    for k, v in items.items()
                }
                d = draw(p, arg, m)
                if d["status"] != "ok":
                    raise ValueError(
                        "Construction failure requires explicit accounting"
                    )
                q = restore(p, d["vertices"])
                checks = inspect(q, ops)
            cache[key] = (m, q, checks)
            if m != "emitted":
                drawings[m] = d
        owner, q, checks = cache[key]
        last = {**checks, "own": satisfies(q, policy)}
        own = choose(first, last)["strict"]
        common = choose(flags["raw"], checks)["strict"]
        if m == "emitted" and not own == common == flags["direct"]["strict"]:
            raise ValueError("Strict choice mismatch")
        decisions[m] = {
            "owner": owner,
            "own": own,
            "common": common,
            "before": first["own"],
            "after": last["own"],
            "candidate_cut": int(bool(last["failed"])),
            "common_after": checks["own"],
        }
    return {"drawings": drawings, "choices": decisions}


def run(val, root, first):
    locked(val / "graded.json", DEVELOPMENT)
    b = root / "edge_balance"
    c = b / "closure"
    meta, ix = inputs(c, "all", "close_program_balance")
    prior, fi = inputs(c / "fallback", "all", "select_closure_fallback")
    _, di = inputs(b / "direct", "all", "direct_balance_controls")
    _, pi = inputs(b / "predict", "all", "predict_edge_balance")
    for path, h in (
        (c, CLOSED),
        (c / "fallback", PICKED),
        (b / "direct", DIRECT),
        (b / "predict", PRED),
    ):
        if digest(path / "all/done.json") != h:
            raise ValueError("Wrong cohort")
    _, texts, _ = answers(val.parent / "paired", val, False)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "cut": prior["cut"],
        "geometry": meta["geometry"],
        "locks": [CLOSED, PICKED, DIRECT, PRED],
        "helpers": {
            **prior["helpers"],
            **signature(
                (
                    "select_closure_fallback",
                    "direct_balance_controls",
                    "grade_direct_balance",
                    "grade_closure_fallback",
                )
            ),
        },
    }

    def evaluate(i, name):
        old = checked(c, ix, i)
        flags = checked(c / "fallback", fi, i)
        direct = checked(b / "direct", di, i)
        raw = checked(b / "predict", pi, i)
        if (
            direct["input"][1] != pi[name]
            or flags["input"] != ix[name]
            or old["input"] != pi[name]
        ):
            raise ValueError("Unpaired inputs")
        try:
            p, ops, err = parse_output(texts["program"][i - 1], "program")
        except ERRORS:
            p = None
        if p is None:
            if direct["items"] or flags["flags"] or old["drawings"]:
                raise ValueError("Unexpected rejection")
            d = {"drawings": {}, "choices": {}}
        else:
            if err or ops is None:
                raise ValueError("Invalid declaration")
            d = alternatives(
                p,
                ops,
                old["drawings"],
                flags["flags"],
                direct["items"],
                raw["predictions"],
            )
        return {"input": [ix[name], fi[name], di[name], pi[name]], **d}

    archive(b / "strict_sources", stamp, first, evaluate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("val", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
