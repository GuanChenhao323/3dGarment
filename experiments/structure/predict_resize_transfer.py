"""Test unchanged propagation on raw outputs from the geometry-and-pairs adapter."""

import argparse
import json
from pathlib import Path

from direct_gather_mode import finish
from draw_port_stream import checked
from paired_program_peers import graph
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from project_stitch_addresses import answers, parse_output
from refine_generated_ease import original

from experiments.structure import evaluate_walk as base
from experiments.structure import predict_envelope_projection as pre

orig = pre.orig
solver = pre.solver
SPEC = Path("docs/resize-transfer.md")
STUDY = "predict_resize_transfer"
MODES = ("equal", "band", "envelope", "lookup")
PAIRS = (
    ("equal", "band"),
    ("equal", "envelope"),
    ("equal", "lookup"),
    ("envelope", "band"),
)


def membership(root):
    folder = root / "paired_fidelity"
    tab = orig.bind(folder, pre.src.src.POOL)
    eligible = {}
    for i in range(1, 501):
        s = checked(folder, tab, i)["scores"]
        eligible[i] = tuple(
            bool(s[k + "_raw"]["verified"]) for k in ("geometry", "program")
        )
    if [sum(a) for a in zip(*eligible.values(), strict=True)] != [59, 58] or sum(
        map(all, eligible.values())
    ) != 47:
        raise ValueError("Wrong parent cohort")
    return eligible


def inputs(validation, draw):
    cases, texts, seal = answers(validation.parent / "paired", validation, False)
    idx = orig.bind(draw, orig.DRAW)
    if seal != orig.DEVELOPMENT or read(draw / "protocol.json")["inputs"] != digest(
        validation / "inputs.json"
    ):
        raise ValueError("Unsealed input")

    def parent(i):
        case = checked(draw, idx, i)
        if case["design"] != cases[i - 1]["design_id"]:
            raise ValueError("Changed input")
        text = texts["geometry"][i - 1]
        obj = json.loads(text)
        p, emitted, _ = parse_output(text, "geometry")
        if emitted is not None or "relations" in obj:
            raise ValueError("Unexpected commands")
        policy = original(case["drawings"]["geometry"], None, "procedure")["operations"]
        return p, policy, graph(obj)

    return idx, cases, parent


def rules(p, lookup):
    geom = solver.rules(p)
    # Both geometry responses are constructed independently of the lookup.
    rule = solver.local.programs(p, lookup, lookup)["lookup"]
    return {"equal": geom["equal"], "band": geom["band"], "lookup": rule}


def choices(scores):
    return {
        a + "_" + b: (
            pre.select(scores[a], scores[b]) if scores else {"fallback": 0, "robust": 0}
        )
        for a, b in PAIRS
    }


def predict(p, lookup):
    ops = rules(p, lookup)
    bands = solver.envelope(p)
    out = []
    for meta, q in orig.attempts(p):
        scores = {}
        if q is not None:
            pin = meta["panel"]
            for k, cmd in ops.items():
                r = solver.local.propagate(p, q, pin, cmd)
                scores[k] = pre.response(q, pin, r, bands, cmd)
            x = solver.solve(p, q, pin, bands)
            scores["envelope"] = pre.response(q, pin, x, bands, None)
        out.append({**meta, "scores": scores, "choices": choices(scores)})
    return out


def run(root, validation, draw, published):
    private(root)
    mask = membership(root)
    idx, _, parent = inputs(validation, draw)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "source": digest(Path(pre.__file__)),
        "engine": digest(Path(solver.__file__)),
        "draw": orig.DRAW,
        "pool": pre.src.src.POOL,
        "helpers": [
            digest(Path(x.__file__))
            for x in (orig, pre.prev, solver.local, solver.bounds)
        ],
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    pilot = [i for i, v in mask.items() if v[0]][:8]
    for part, ids in (("first", pilot), ("all", range(1, 501))):
        if published:
            base.check(out, part)
        if part == "all":
            base.check(out, "first")
        files = {}
        count = 0
        for i in ids:
            f = out / f"case_{i:03d}.json"
            data = []
            key = None
            if mask[i][0]:
                p, policy, key = parent(i)
                data = predict(p, policy)
            obj = {
                "rank": i,
                "source": digest(out / "protocol.json"),
                "input": idx[f.name],
                "graph": key,
                "edits": data,
            }
            if not published and (part == "first" or i not in pilot):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Different response")
            files[f.name] = digest(f)
            count += len(data)
            if i % 100 == 0:
                print(i, flush=True)
        if not published:
            finish(out, part, files)
        base.check(out, part)
        print(part, count, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "validation", "draw"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
