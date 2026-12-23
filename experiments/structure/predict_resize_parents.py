"""Re-evaluate the frozen resize responses on raw drawings and three projections."""

import argparse
from pathlib import Path

from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from project_stitch_addresses import answers, parse_output
from refine_generated_ease import impose, original

from experiments.structure import evaluate_walk as base
from experiments.structure import grade_pinned_resize as prev
from experiments.structure import predict_pinned_resize as src
from sewable.gen.stitch_program import compact

SPEC = Path("docs/resize-parents.md")
STUDY = "predict_resize_parents"
PARENTS = ("equal", "raw", "emitted", "procedure")
POOL = "27eb92c3b364dad3a83528eea475ba93425ea69516b7a8755697db0e182662a7"


def membership(root):
    folder = root / "paired_fidelity"
    tab = src.bind(folder, POOL)

    def selected(i):
        masks = checked(folder, tab, i)["scores"]
        return [k for k in PARENTS if masks["program_" + k]["verified"]]

    ids = {i: selected(i) for i in range(1, 501)}
    if [sum(k in v for v in ids.values()) for k in PARENTS] != [59, 58, 76, 73] or sum(
        len(v) == 4 for v in ids.values()
    ) != 43:
        raise ValueError("Changed cohort")
    return ids


def inputs(validation, draw):
    cases, texts, seal = answers(validation.parent / "paired", validation, False)
    idx = src.bind(draw, src.DRAW)
    if seal != src.DEVELOPMENT or read(draw / "protocol.json")["inputs"] != digest(
        validation / "inputs.json"
    ):
        raise ValueError("Different development split")

    def parents(i, which):
        if not which:
            return {}
        case = checked(draw, idx, i)
        if case["design"] != cases[i - 1]["design_id"]:
            raise ValueError("Wrong image")
        p, emitted, _ = parse_output(texts["program"][i - 1], "program")
        item = case["drawings"]["program"]
        if emitted != original(item, None, "emitted")["operations"]:
            raise ValueError("Different requests")
        lookup = original(item, None, "procedure")["operations"]
        data = {}
        for k in which:
            q = p if k == "raw" else impose(p, original(item, None, k)["vertices"])
            data[k] = q, src.engine.programs(q, emitted, lookup)
        return data

    return idx, parents


def identity(p, ops):
    return compact([{k: v.vertices.tolist() for k, v in p.panels.items()}, ops])


def predict(parents, old):
    outputs = {}
    reuse = {}
    for k, (p, ops) in parents.items():
        token = identity(p, ops)
        if token in reuse:
            outputs[k] = {"owner": reuse[token]}
        elif k == "equal":
            outputs[k] = {"owner": "prior"}
        else:
            outputs[k] = {"edits": src.predict(p, ops)}
        reuse.setdefault(token, k)
    if bool(old["attempts"]) != ("equal" in parents):
        raise ValueError("Earlier eligibility changed")
    return outputs


def run(root, validation, draw, published):
    private(root)
    mask = membership(root)
    idx, parents = inputs(validation, draw)
    earlier = root / src.STUDY
    ff = src.bind(earlier, prev.PRED)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "source": digest(Path(src.__file__)),
        "engine": digest(Path(src.engine.__file__)),
        "validation": src.DEVELOPMENT,
        "draw": src.DRAW,
        "pool": POOL,
        "prior": prev.PRED,
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    pilot = [i for i, v in mask.items() if v][:8]
    for part, ids in (("first", pilot), ("all", range(1, 501))):
        if published:
            base.check(out, part)
        if part == "all":
            base.check(out, "first")
        files = {}
        for i in ids:
            f = out / f"case_{i:03d}.json"
            old = checked(earlier, ff, i)
            if old["input"] != idx[f.name]:
                raise ValueError("Different drawing")
            data = predict(parents(i, mask[i]), old)
            obj = {
                "rank": i,
                "source": digest(out / "protocol.json"),
                "input": idx[f.name],
                "parents": data,
            }
            if not published and (part == "first" or i not in pilot):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Different prediction")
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
