"""Choose the first clean and compliant output without access to evaluation records."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand

SOURCES = {
    "typed_construction": "draw_typed_construction",
    "supported_ease": "draw_supported_ease",
}
HASHES = [
    "596de98cf8bb8c85801eefacaffb2acc2915738a46c0a62e1089c95f3c0c90e8",
    "1959e5986e5e8205af53a9a8f77e6f414226ac0c8515fa08ca8a7cf9779dbbea",
]
BASE = ("no_ease", "early", "equal_start", "separate_start")
NEW = ("supported", "uniform", "role", "frequency")
SETS = {"timing": BASE, "ease": BASE[:2] + NEW, "all": BASE + NEW}


def fallback(arms, checks):
    return next((k for k in arms if checks[k]["eligible"]), arms[0])


def status(item):
    d = item["drawing"]
    sol = item["solution"]
    if d["status"] != "ok" or sol["status"] != "ok":
        return {"valid": 0, "clean": 0, "own": 0, "eligible": 0}
    obj = d["geometry"]
    ops = expand(obj, item["rules"])
    p = parse_output(compact(obj), "geometry")[0]
    q = restore(p, **sol["step"])
    own = int(bool(ops) and all(residual(q, op) <= 3 for op in ops))
    clean = int(not failures(q))
    return {"valid": 1, "clean": clean, "own": own, "eligible": clean * own}


def select(a, b):
    results = {}
    cache = {}
    i = a["entries"][a["owners"]["no_ease"]]
    for k in SETS["all"]:
        t = a if k in BASE else b
        item = t["entries"][t["owners"][k]]
        if item["rules"] != i["rules"]:
            raise ValueError("Different final program")
        key = compact([item["drawing"], item["solution"]])
        if key not in cache:
            cache[key] = status(item)
        results[k] = cache[key]
    return {
        "checks": results,
        "unique": len(cache),
        "choice": {tag: fallback(v, results) for tag, v in SETS.items()},
    }


def run(root, first):
    private(root)
    src = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in SOURCES}
    if list(hashes.values()) != HASHES:
        raise ValueError("Wrong drawings")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": hashes,
        "helpers": {
            **src["supported_ease"][0]["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "guard_cut_geometry",
                    "free_boundary_lengths",
                    "solve_local_seam_graph",
                    "score_stitch_program",
                )
            ),
        },
        "plan": digest(Path("docs/selection-ceiling.md")),
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        a, b = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if b["input"]["typed_construction"] != sig["typed_construction"]:
            raise ValueError("Different input")
        rows.append({"rank": i, "input": sig, **select(a, b)})
        if i % 50 == 0:
            print("checked", i, flush=True)
    seal(root / "construction_choice", stamp, rows, first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
