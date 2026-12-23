"""Choose between a vector drawing and a direct 8B drawing using only their outputs."""

import argparse
from pathlib import Path

from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from project_stitch_addresses import ERRORS, answers, parse_output
from refine_generated_ease import impose, original
from score_coupled_images import displacement
from solve_local_seam_graph import residual

from experiments.structure import evaluate_walk as base
from experiments.structure import predict_pinned_resize as orig
from sewable.gen.stitch_program import compact, expand

SPEC = Path("docs/generator-fallback.md")
STUDY = "predict_generator_fallback"
DRAW = "0bfd4c055dd0b96767e0ef55c47d1f7da05cc49308e5b438d8636701eb9ae70d"
RULE = "03ced6032a611ad855ef600335ac8cec0e47d21f2235697d8d6c9c6e28fc7c22"
IMAGES = "d69f60c5fab8e9bc36aa9806ced52b777949ff453c0bb4ffb538affca6be8a3b"
DIRECT = {
    "geometry": ("geometry", "procedure"),
    "program": ("program", "emitted"),
    "lookup": ("program", "procedure"),
}


def checks(p, q, ops):
    if not ops or len(ops) != len(q.stitches) or displacement(p, q) > 10.00001:
        raise ValueError("Wrong projection")
    return {
        "cut": int(bool(failures(q))),
        "bad": sum(residual(q, o) > 3 for o in ops),
        "count": len(ops),
    }


def vector(raw, codes):
    entry = raw["drawings"][raw["owners"]["joint"]]["entries"]["separate"]
    obj = entry["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    if (
        codes["policies"]["separate"] != entry["rules"]
        or entry["solution"]["status"] != "ok"
    ):
        raise ValueError("Missing vector solution")
    q = restore(p, **entry["solution"]["step"])
    return checks(p, q, expand(obj, codes["policies"]["interval"]))


def direct(text, arm, method, item):
    try:
        p, cmd, _ = parse_output(text, arm)
    except ERRORS as exc:
        if item != {"invalid": str(exc)}:
            raise ValueError("Changed rejection") from exc
        return None
    solution = original(item, None, method)
    if solution["status"] in ("solver_failed", "relation_rejected"):
        return None
    if solution["status"] != "ok" or (
        method == "emitted" and cmd != solution["operations"]
    ):
        raise ValueError("Changed solution")
    return checks(p, impose(p, solution["vertices"]), solution["operations"])


def select(values):
    def good(v, own):
        return v is not None and not v["cut"] and (not own or not v["bad"])

    return {
        mode: {
            k: int(not good(values["vector"], own) and good(values[k], own))
            for k in DIRECT
        }
        for mode, own in (("both", True), ("cut", False))
    }


def produce(values):
    return {"checks": values, "choices": select(values)}


def run(root, validation, draw, published):
    private(root)
    paired = validation.parent / "paired"
    cases, texts, seal = answers(paired, validation, False)
    if (
        seal != orig.DEVELOPMENT
        or digest(paired / "geometry.val.jsonl") != IMAGES
        or read(draw / "protocol.json")["inputs"] != digest(validation / "inputs.json")
    ):
        raise ValueError("Wrong input")
    archives = [
        (d, orig.bind(d, h))
        for d, h in (
            (root / "draw", DRAW),
            (root / "joint_ease", RULE),
            (draw, orig.DRAW),
        )
    ]
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "draw": DRAW,
        "rule": RULE,
        "direct": orig.DRAW,
        "images": IMAGES,
        "validation": seal,
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    for part, n in (("first", 8), ("all", 500)):
        if published:
            base.check(out, part)
        if part == "all":
            base.check(out, "first")
        files = {}
        for i in range(1, n + 1):
            f = out / f"case_{i:03d}.json"
            raw, codes, other = [checked(d, ff, i) for d, ff in archives]
            sig = [ff[f.name] for d, ff in archives]
            if (
                codes["input"] != [raw["input"], sig[0]]
                or other["design"] != cases[i - 1]["design_id"]
            ):
                raise ValueError("Wrong order")
            values = {"vector": vector(raw, codes)}
            for k, (arm, method) in DIRECT.items():
                values[k] = direct(
                    texts[arm][i - 1], arm, method, other["drawings"][arm]
                )
            obj = {
                "rank": i,
                "source": digest(out / "protocol.json"),
                "input": sig,
                **produce(values),
            }
            if not published and (part == "first" or i > 8):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Different choice")
            files[f.name] = digest(f)
            if i % 100 == 0:
                print(i, flush=True)
        if not published:
            finish(out, part, files)
        base.check(out, part)
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "validation", "draw"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
