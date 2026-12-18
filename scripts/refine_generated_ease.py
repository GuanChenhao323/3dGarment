"""Apply a frozen post-step to four independently generated rule policies."""

import argparse
from pathlib import Path

import numpy as np
from audit_amount_prior import EXEC
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from paired_program_peers import DEVELOPMENT, DRAW, archive, locked
from predict_stitch_program import digest
from project_stitch_addresses import answers
from refine_directed_ease import refine
from score_coupled_images import displacement
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

PLAN = Path("docs/generated-ease-margin.md")
POLICIES = (
    "geometry_procedure",
    "program_procedure",
    "program_emitted",
    "program_prior",
)


def original(item, prior, method):
    if method == "prior":
        if "prior" in prior["solutions"]:
            return prior["solutions"]["prior"]
        if prior["owners"]["prior"] != "emitted":
            raise ValueError("Missing Prior")
        method = "emitted"
    variants = item["variants"]
    s = variants[method]
    return variants[s["owner"]] if "owner" in s else s


def impose(origin, vertices):
    if vertices.keys() != origin.panels.keys():
        raise ValueError("Changed panels")
    p = origin.copy()
    for k, panel in p.panels.items():
        panel.vertices[:] = vertices[k]
        panel.sync_edges()
        l1 = np.abs(panel.vertices - origin.panels[k].vertices).sum(axis=1)
        if not np.isfinite(l1).all() or np.any(l1 > 10.00001):
            raise ValueError("Outside original movement budget")
    return p


def margin(origin, s):
    if s["status"] != "ok":
        raise ValueError("Missing original projection")
    ops = s["operations"]
    ease = [op for op in ops if op[0] == "ease"]
    if not ease:
        return {"ease": 0, "before": 0, "after": 0}
    p = impose(origin, s["vertices"])
    if abs(displacement(origin, p) - s["motion"]) > 1e-7:
        raise ValueError("Wrong baseline")
    before = sum(int(residual(p, op) > 1) for op in ease)
    q = refine(origin, p, ops)
    after = sum(int(residual(q, op) > 1) for op in ease)
    if after > before or (not before and p is not q):
        raise ValueError("Changed guard")
    z = {"ease": len(ease), "before": before, "after": after}
    if p is not q:
        vertices = {k: v.vertices.tolist() for k, v in q.panels.items()}
        restored = impose(origin, vertices)
        if any(residual(restored, op) > max(3, residual(p, op)) + 1e-8 for op in ops):
            raise ValueError("Unprotected seam")
        z["update"] = {
            "vertices": vertices,
            "operations": ops,
            "status": "ok",
            "motion": displacement(origin, restored),
        }
    return z


def run(val, draw, root, first):
    locked(val / "graded.json", DEVELOPMENT)
    prior = root / "prior_exec"
    if (
        digest(draw / "all/done.json") != DRAW
        or digest(prior / "all/done.json") != EXEC
    ):
        raise ValueError("Changed inputs")
    meta, df = inputs(draw, "all", "project_stitch_addresses")
    _, pf = inputs(prior, "all", "execute_amount_prior")
    cases, texts, _ = answers(val.parent / "paired", val, False)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "draw": DRAW,
        "prior": EXEC,
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "execute_amount_prior",
                    "refine_directed_ease",
                    "guard_cut_geometry",
                    "paired_program_peers",
                    "score_coupled_images",
                    "solve_local_seam_graph",
                    "score_stitch_program",
                )
            ),
        },
    }

    def evaluate(i, name):
        d = checked(draw, df, i)
        e = checked(prior, pf, i)
        if e["input"][0] != df[name] or d["design"] != cases[i - 1]["design_id"]:
            raise ValueError("Different design")
        raw = {}
        policies = {}
        for key in POLICIES:
            arm, m = key.split("_")
            item = d["drawings"][arm]
            if "invalid" in item:
                policies[key] = None
                continue
            if arm not in raw:
                raw[arm] = parse_output(texts[arm][i - 1], arm)[0]
            policies[key] = margin(raw[arm], original(item, e, m))
        return {"input": [df[name], pf[name]], "policies": policies}

    archive(root / "ease_margin", stamp, first, evaluate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "draw", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
