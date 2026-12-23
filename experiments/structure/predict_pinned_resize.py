"""Seal whole-garment responses to the archived resize intervention."""

import argparse
import json
from pathlib import Path

import numpy as np
from direct_gather_mode import finish
from draw_port_stream import checked
from paired_program_peers import DEVELOPMENT, DRAW, locked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from project_stitch_addresses import answers, parse_output
from refine_generated_ease import impose, original
from screen_panel_edits import resize
from seam_fragments import signature

from experiments.structure import evaluate_walk as base
from experiments.structure import pinned_resize as engine
from sewable.gen.stitch_program import compact

SPEC = Path("docs/pinned-resize.md")
STUDY = "predict_pinned_resize"
MASK = "222e50f3f6e46e7e7b8f6ace6a38ef242458211f79782fcd58afd185996d0aa9"


def bind(d, k):
    m = locked(d / "all/done.json", k)
    if digest(d / "protocol.json") != m["source"]:
        raise ValueError("Wrong source")
    return m["files"]


def eligibility(peers, draws):
    # Dispatch on a single pre-existing parent eligibility bit per image.
    grade = peers / "grade"
    idx = bind(grade, MASK)
    selected = []
    for i in range(1, 501):
        r = checked(grade, idx, i)
        if r["input"][0] != draws[f"case_{i:03d}.json"]:
            raise ValueError("Wrong pool")
        if r["scores"]["equal"]["verified"]:
            selected.append(i)
    if len(selected) != 59 or min(selected) != 11:
        raise ValueError("Changed parent selection")
    return selected


def inputs(validation, draw):
    cases, texts, seal = answers(validation.parent / "paired", validation, False)
    idx = bind(draw, DRAW)
    if seal != DEVELOPMENT or read(draw / "protocol.json")["inputs"] != digest(
        validation / "inputs.json"
    ):
        raise ValueError("Different development split")

    def parent(i):
        case = checked(draw, idx, i)
        if case["design"] != cases[i - 1]["design_id"]:
            raise ValueError("Wrong image")
        p, emitted, _ = parse_output(texts["program"][i - 1], "program")
        record = case["drawings"]["program"]
        if emitted != original(record, None, "emitted")["operations"]:
            raise ValueError("Wrong emitted requests")
        lookup = original(record, None, "procedure")["operations"]
        q = impose(p, original(record, None, "equal")["vertices"])
        return q, engine.programs(q, emitted, lookup)

    return idx, parent


def attempts(p):
    panels = sorted({r[0] for s in p.stitches for r in (s.a, s.b)})
    for name in panels:
        for axis in (0, 1):
            for sign in (-1, 1):
                zero = int(np.ptp(p.panels[name].vertices[:, axis]) == 0)
                yield (
                    {"panel": name, "axis": axis, "sign": sign, "zero": zero},
                    None if zero else resize(p, name, axis, sign),
                )


def predict(p, programs):
    records = []
    for meta, q in attempts(p):
        results = {}
        owners = {}
        if q is not None:
            pin = meta["panel"]
            for k, ops in programs.items():
                token = compact(ops)
                if token in owners:
                    results[k] = {"owner": owners[token]}
                    continue
                owners[token] = k
                out = engine.propagate(p, q, pin, ops)
                if not np.array_equal(q.panels[pin].vertices, out.panels[pin].vertices):
                    raise ValueError("Moved pin")
                vertices = {}
                for n, v in out.panels.items():
                    if (
                        not np.abs(v.vertices - p.panels[n].vertices).sum(axis=1).max()
                        <= 10.00001
                    ):
                        raise ValueError("Budget")
                    if not np.array_equal(v.vertices, q.panels[n].vertices):
                        vertices[n] = v.vertices.tolist()
                results[k] = {
                    "vertices": vertices,
                    "bad": int(np.count_nonzero(engine.excess(out, ops))),
                }
        records.append({**meta, "solutions": results})
    return records


def run(root, validation, draw, peers, published):
    private(root)
    idx, parent = inputs(validation, draw)
    selected = eligibility(peers, idx)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "engine": digest(Path(engine.__file__)),
        "validation": DEVELOPMENT,
        "draw": DRAW,
        "mask": MASK,
        "helpers": signature(
            (
                "screen_panel_edits",
                "project_stitch_addresses",
                "score_stitch_program",
                "solve_local_seam_graph",
                "refine_generated_ease",
                "repair_rectangular_panels",
            )
        ),
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    for part, ids in (("first", selected[:8]), ("all", range(1, 501))):
        if published:
            base.check(out, part)
        if part == "all":
            base.check(out, "first")
        files = {}
        count = 0
        for i in ids:
            f = out / f"case_{i:03d}.json"
            data = predict(*parent(i)) if i in selected else []
            obj = json.loads(
                compact(
                    {
                        "rank": i,
                        "source": digest(out / "protocol.json"),
                        "input": idx[f.name],
                        "attempts": data,
                    }
                )
            )
            if not published and (part == "first" or i not in selected[:8]):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Different prediction")
            files[f.name] = digest(f)
            count += len(data)
            if i % 100 == 0:
                print(i, flush=True)
        if part == "all" and count != 888:
            raise ValueError("Wrong attempts")
        if not published:
            finish(out, part, files)
        base.check(out, part)
        print(part, count, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "validation", "draw", "peers"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
