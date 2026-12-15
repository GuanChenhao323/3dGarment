"""Execute transferred instructions on the original free drawings without any target information."""

import argparse
from pathlib import Path

import numpy as np
from bound_paired_assignments import DRAW
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from score_coupled_images import displacement
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from select_by_draft import ARMS, predictions
from solve_local_seam_graph import solve_local

from sewable.gen.stitch_program import compact

NEW = ("reader", "mixed")


def project(text, arm, proposal, archive, pilot):
    try:
        p = parse_output(text, arm)[0]
    except ERRORS as e:
        if proposal["status"] != "rejected" or archive != {"invalid": str(e)}:
            raise ValueError("Generation changed") from e
        return archive
    keys = sorted(pair(s.a, s.b) for s in p.stitches)
    memo = {}
    for k, r in archive["variants"].items():
        if r.get("status") == "ok":
            memo[compact(r["operations"])] = r
    variants = {}
    for k in ("procedure", *NEW):
        actions = proposal["candidates"][k]
        if [pair(*op[1:3]) for op in actions] != keys:
            raise ValueError("Wrong stitch set")
        token = compact(actions)
        if k == "procedure" and token not in memo:
            raise ValueError("Missing original control")
        if token not in memo or (pilot and k == "procedure"):
            try:
                q = solve_local(p, actions) if actions else p
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as e:
                variants[k] = {
                    "status": "solver_failed",
                    "operations": actions,
                    "reason": str(e),
                }
                if k == "procedure":
                    raise ValueError("Failed replay") from e
                continue
            motion = displacement(p, q)
            if not motion <= 10.00001:
                raise ValueError("Motion outside budget")
            r = {
                "status": "ok",
                "operations": actions,
                "motion": motion,
                "vertices": {n: v.vertices.tolist() for n, v in q.panels.items()},
            }
            if token in memo and r != memo[token]:
                raise ValueError("Changed replay coordinates")
            memo[token] = r
        variants[k] = memo[token]
    return {"variants": variants}


def run(validation, draw, head, first):
    part = "first" if first else "all"
    out = head / "project"
    if (
        not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve())
        or digest(draw / "all/done.json") != DRAW
    ):
        raise ValueError("Wrong study")
    meta, mf = inputs(head / "mix", "all", "compose_draft_amounts")
    _, df = inputs(draw, "all", "project_stitch_addresses")
    if meta["draw"] != DRAW:
        raise ValueError("Mismatched controls")
    data, text = predictions(validation)
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "mix": digest(head / "mix/all/done.json"),
            "draw": DRAW,
            "helpers": signature(
                (
                    "compose_draft_amounts",
                    "select_by_draft",
                    "score_stitch_program",
                    "solve_local_seam_graph",
                    "score_coupled_images",
                    "compare_visible_repairs",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "solve_draft_amounts")[1]
    files = {}
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        d = checked(draw, df, i)
        mix = checked(head / "mix", mf, i)
        if mix["old"] != df[name] or d["design"] != data["cases"][i - 1]["design_id"]:
            raise ValueError("Mixed rows")
        if pilot and i <= 120:
            obj = checked(out, pilot, i)
            if obj["input"] != mf[name]:
                raise ValueError("Pilot drift")
        else:
            values = {
                a: project(text[a][i - 1], a, mix["mixes"][a], d["drawings"][a], first)
                for a in ARMS
            }
            obj = {"source": h, "rank": i, "input": mf[name], "drawings": values}
            record_json(out / name, obj)
        files[name] = digest(out / name)
        if i % 25 == 0:
            print(i, flush=True)
    finish(out, part, files)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "draw", "head"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
