"""Apply local gather adjustments to sealed autonomous 8B projections before grading."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from cross_generator_coverage import SOURCES
from draw_port_stream import checked
from paired_endpoint import DEVELOPMENT, locked
from predict_stitch_program import digest, read
from project_stitch_addresses import answers
from refine_generated_ease import impose, original
from score_coupled_images import displacement
from score_stitch_program import parse_output
from seam_fragments import signature

from experiments.structure import draw_supervision as store
from experiments.structure import gather_neighbors as solver
from sewable.gen.stitch_program import compact

STUDY = "gather_neighbors"
SPEC = Path("docs/gather-neighbors.md")
POLICIES = ("program_emitted", "program_procedure", "geometry_procedure")
ARMS = ("base", "open", "protected")


def check(value):
    if not value:
        raise ValueError("Gather refinement drift")


def adjust(raw, s, protect):
    check(s["status"] == "ok")
    p = impose(raw, s["vertices"])
    check(abs(displacement(raw, p) - s["motion"]) < 1e-7)
    ops = s["operations"]
    try:
        q, code = solver.refine(raw, p, ops, protect)
    except (ArithmeticError, ValueError, np.linalg.LinAlgError, RuntimeError) as exc:
        return {"state": "failed", "reason": type(exc).__name__}
    rec = {"state": code}
    if p is not q:
        v = {k: panel.vertices.tolist() for k, panel in q.panels.items()}
        q = impose(raw, v)
        rec.update(vertices=v, motion=displacement(raw, q))
    return rec


def generate(i, path, files, cases, text):
    d = checked(path, files, i)
    name = f"case_{i:03d}.json"
    check(d["design"] == cases[i - 1]["design_id"] and cases[i - 1]["rank"] == i)
    rows = {}
    for key in POLICIES:
        arm, m = key.split("_")
        item = d["drawings"][arm]
        if "invalid" in item:
            rows[key] = {"rejected": True}
            continue
        raw, emitted, _ = parse_output(text[arm][i - 1], arm)
        s = original(item, None, m)
        if m == "emitted":
            check(compact(s["operations"]) == compact(emitted))
        rows[key] = {a: adjust(raw, s, a == "protected") for a in ARMS[1:]}
    return {"source_row": files[name], "policies": rows}


def run(root, val, adr, full, published):
    store.old.private(root)
    locked(val / "graded.json", DEVELOPMENT)
    path = adr / "inputs/generated"
    cfg, files = inputs(path, "all", SOURCES["draw8"][0])
    data = val.parent / "paired"
    cases, text, source = answers(data, val, False)
    check(
        digest(path / "all/done.json") == SOURCES["draw8"][1]
        and cfg["paired"] == digest(data / "paired.json")
        and read(path / "all_source.json") == {"source": source}
        and files["all_source.json"] == digest(path / "all_source.json")
    )
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": {},
        "draw": SOURCES["draw8"][1],
        "source": source,
        "validation": DEVELOPMENT,
        "modules": [digest(Path(k.__file__)) for k in (solver, store)],
        "helpers": signature(
            (
                "guard_cut_geometry",
                "refine_directed_ease",
                "solve_local_seam_graph",
                "refine_generated_ease",
                "score_coupled_images",
                "score_stitch_program",
                "project_stitch_addresses",
                "compare_vertex_transfer",
                "draw_port_stream",
                "predict_stitch_program",
            )
        ),
    }
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: generate(i, path, files, cases, text),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
