"""Draw image-only anonymous patterns. Isolate the optional count diagnostic."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import fit_packed_image as fit
from experiments.structure import grade_count_prefix as grade

codec = fit.codec
stream = fit.stream
store = grade.store
STUDY = "packed_image_draw"


def decode(row, program):
    _z, n, mask, end, role, flip, kind, xy, op, r, mat = row
    if not all(np.isfinite(a).all() for a in row):
        raise ValueError("Nonfinite outputs")
    count = int(n)
    if mask.sum() != count:
        raise ValueError("Mask drift")
    size, seams = codec.decode(
        end[:count],
        role[:count],
        mat[:count, :count],
        flip[:count].argmax(1),
        np.zeros(count, dtype=int),
        [0] * count,
    )
    offsets = np.cumsum([0, *size[:-1]])
    links = []
    for a, b, f, _ in seams:
        j = offsets[a[0]] + a[1]
        rule = stream.decode_rule([*op[j], 0, *r[j]]) if program else 0
        links.append((a, b, f, rule))
    packed = codec.decode(*codec.encode(size, links))
    if packed != (size, links):
        raise ValueError("Instruction moved")
    try:
        plan = codec.compile_plan(*packed)
    except ValueError as exc:
        if str(exc) not in ("Too many actions", "Too many open seams"):
            raise
        return {"count": count, "failure": str(exc)}
    tokens = plan["actions"]
    edge = np.asarray(tokens) >= stream.FREE
    kinds = np.zeros(len(tokens), dtype=int)
    kinds[edge] = kind[:count].argmax(1)
    values = np.zeros((len(tokens), 14))
    values[edge] = np.sinh(xy[:count].astype(float)) * stream.SCALE
    drawing, _ = stream.draw(tokens, kinds, values)
    if drawing["stitches"] != plan["stitches"]:
        raise ValueError("Drawing drift")
    return {"count": count, "plan": plan, "drawing": drawing}


def load(root, arm, receipt, tag):
    path = root / (fit.STUDY + "_" + arm)
    ck = path / "all/packed.pt"
    f = path / "all/done.json"
    m = read(f)
    if not (
        read(path / "protocol.json") == tag
        and digest(f) == receipt
        and m["source"] == digest(path / "protocol.json")
        and m["checkpoint"] == digest(ck)
        and m["n"] == 10000
        and m["arm"] == arm
    ):
        raise ValueError("Wrong fit")
    torch.manual_seed(fit.reg.SEED)
    model = fit.Generator()
    if fit.reg.parameters(model) != m["initial"]:
        raise ValueError("Initial weights drift")
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
    if fit.reg.parameters(model) != m["final"]:
        raise ValueError("Final weights drift")
    return model.eval()


def counts(root, paired, refs):
    cfg = read(root / "height_grade/protocol.json")
    if digest(paired / "paired.json") != cfg["paired"] or digest(refs) != cfg["refs"]:
        raise ValueError("Count source drift")
    return [
        sum(grade.structure(json.loads(ref["geometry_text"]))[0].values())
        for ref in grade.cohort(paired, refs)
    ]


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    root,
    tower,
    cells,
    first,
    second,
    diagnostic,
    full,
    published,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, _, cfg = fit.reg.backbone(features, data, serial, plain, "val")
    _, parent = fit.prior.inventory(root, "all")
    state = {}
    for k in ("mean", "std"):
        path = root / "regional_fit/all" / (k + ".npy")
        if digest(path) != parent["state"][k]:
            raise ValueError("Normalization drift")
        state[k] = np.load(path, allow_pickle=False)
    x, _ = fit.reg.visual(features, tower, cells, "val", 500, state)
    models = {}
    receipts = dict(zip(fit.ARMS, [first, second], strict=True))
    for arm in fit.ARMS:
        tag = fit.protocol(root, features, tower, cells, cfg, data, arm)
        models[arm] = load(root, arm, receipts[arm], tag)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(fit.SPEC),
        "training": digest(Path(fit.__file__)),
        "archives": {},
        "paired": cfg["paired"],
        "receipts": receipts,
    }
    study = STUDY
    hint = None
    if diagnostic:
        study += "_count"
        ns = counts(root, *diagnostic)
        if len(ns) != 500:
            raise ValueError("Wrong count source")
        hint = torch.tensor(ns)
        tag["reference_counts"] = ns

    def process(i, items, sig):
        result = {}
        for arm, model in models.items():
            out = model(x[i - 1 : i], None if hint is None else hint[i - 1 : i])
            result[arm] = decode([v[0].numpy() for v in out], arm == "program")
        return {"outputs": result}

    store.stage(root, study, tag, full, published, process)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in fit.height.ARGS:
        if name != "paired":
            cli.add_argument(name, type=Path)
    cli.add_argument("first")
    cli.add_argument("second")
    cli.add_argument("--diagnostic", nargs=2, type=Path)
    for name in ("--full", "--published"):
        cli.add_argument(name, action="store_true")
    run(**vars(cli.parse_args()))
