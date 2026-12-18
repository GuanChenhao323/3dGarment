"""Use the upper endpoint as a temporary numerical target for predicted ease."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from cross_generator_coverage import SOURCES
from draw_port_stream import checked
from marginal_draw import seal
from paired8_transfer import reconstruct
from paired_endpoint import DEVELOPMENT, locked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from project_stitch_addresses import answers
from score_coupled_images import displacement
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import solve_local

from sewable.gen.stitch_program import compact

PLAN = Path("docs/ease-endpoint.md")
ARMS = ("geometry_procedure", "program_procedure", "program_emitted")


def numerical(ops):
    return [
        ["gather", a, b, 1 + u[0]] if k == "ease" else [k, a, b, *u]
        for k, a, b, *u in ops
    ]


def project(text, arm, d, policy, replay):
    if "invalid" in d:
        return {"status": "generation_rejected"}
    variants = d["variants"]
    v = variants[policy]
    if "owner" in v:
        v = variants[v["owner"]]
    if v["status"] != "ok":
        if v["status"] == "solver_failed":
            raise ValueError("Must also attempt failed baseline")
        return {"status": v["status"]}
    p, emitted, _ = parse_output(text, arm)
    original, ops = reconstruct(p, variants, policy)
    if policy == "emitted" and compact(ops) != compact(emitted):
        raise ValueError("Emitted program mismatch")
    count = sum(t[0] == "ease" for t in ops)
    if not count:
        return {"status": "same", "ease": 0}
    if replay and displacement(original, solve_local(p, ops)) > 1e-7:
        raise ValueError("Failed baseline replay")
    try:
        q = solve_local(p, numerical(ops))
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as err:
        return {"status": "solver_failed", "ease": count, "reason": str(err)}
    motion = displacement(p, q)
    if not motion <= 10.00001:
        raise ValueError("Over budget")
    vertices = {name: v.vertices.tolist() for name, v in q.panels.items()}
    if vertices == v["vertices"]:
        return {"status": "same", "ease": count}
    return {
        "status": "ok",
        "ease": count,
        "vertices": vertices,
        "motion": motion,
        "operations": ops,
    }


def run(root, val, adr, first):
    private(root)
    locked(val / "graded.json", DEVELOPMENT)
    path = adr / "inputs/generated"
    m, f = inputs(path, "all", SOURCES["draw8"][0])
    paired = val.parent / "paired"
    cases, texts, src = answers(paired, val, False)
    h = digest(path / "all/done.json")
    if not (
        h == SOURCES["draw8"][1]
        and m["paired"] == digest(paired / "paired.json")
        and f["all_source.json"] == digest(path / "all_source.json")
        and read(path / "all_source.json") == {"source": src}
    ):
        raise ValueError("Different drawings")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "draw": h,
        "validation": DEVELOPMENT,
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "project_stitch_addresses",
                    "paired8_transfer",
                    "paired_endpoint",
                    "cross_generator_coverage",
                    "marginal_draw",
                    "repair_rectangular_panels",
                )
            ),
        },
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        old = checked(path, f, i)
        if old["design"] != cases[i - 1]["design_id"]:
            raise ValueError("Misordered inputs")
        out = {}
        for k in ARMS:
            arm, policy = k.split("_")
            out[k] = project(
                texts[arm][i - 1], arm, old["drawings"][arm], policy, i in PILOT
            )
        rows.append({"rank": i, "input": f[f"case_{i:03d}.json"], "outputs": out})
        if i % 100 == 0:
            print("solved", i, flush=True)
    seal(root / "ease_endpoint", stamp, rows, first)
    print(
        "changed", sum(x["status"] == "ok" for r in rows for x in r["outputs"].values())
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
