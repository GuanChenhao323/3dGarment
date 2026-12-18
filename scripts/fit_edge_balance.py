"""Estimate conditional log length ratios from training-only sufficient statistics."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from compare_visible_repairs import pair
from fit_stitch_address_table import config
from predict_stitch_program import digest, read, record_json
from probe_mate_length import curve
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand
from sewable.gen.train import target_of

PLAN = Path("docs/program-edge-balance.md")


def keys(a, b, f, sizes):
    if a >= b:
        raise ValueError("Expected canonical order")
    return compact([a, b, f, sizes[a[0]], sizes[b[0]]]), compact([a, b, f]), "all"


def role(op):
    if op[0] == "seam_equal":
        return [0.0, 0.0, 0.0, 0.0]
    sign = 1 if tuple(op[1]) < tuple(op[2]) else -1
    if op[0] == "ease":
        return [sign, 10 * sign * math.log1p(op[3]), 0.0, 0.0]
    if op[0] == "gather":
        return [0.0, 0.0, sign, 10 * sign * math.log(op[3])]
    raise ValueError("Unsupported instruction")


def scale(a, b):
    if not (min(a, b) >= 0 and math.isfinite(a + b)):
        raise ValueError("Invalid length")
    return math.sqrt(max(0.1, a) * max(0.1, b))


def features(m, extras):
    t = math.log(m / 100)
    return [1.0, t, t * t, *extras]


def extract(obj):
    labels = obj.pop("relations")
    ops = expand(obj, labels)
    panels = {v["name"]: v for v in obj["panels"]}
    sizes = {k: len(v["edges"]) for k, v in panels.items()}
    for s, op in zip(obj["stitches"], ops, strict=True):
        a, b = pair(*s[:2])
        if (a, b) != pair(*op[1:3]):
            raise ValueError("Wrong stitch")
        u, v = [float(curve(panels[x], i).length()) for x, i in (a, b)]
        t = math.log(max(0.1, u) / max(0.1, v))
        yield (
            keys(a, b, s[2], sizes),
            np.array([*features(scale(u, v), role(op)), t]),
            int(min(u, v) < 0.1),
        )


def model(gram):
    z = {"n": int(gram[0, 0])}
    for name, size in (("blind", 3), ("rule", 7)):
        penalty = np.eye(size)
        penalty[0, 0] = 0
        coef = np.linalg.solve(gram[:size, :size] + penalty, gram[:size, -1])
        if not np.isfinite(coef).all():
            raise ValueError("Nonfinite fit")
        z[name] = coef.tolist()
    return z


def stamp(data):
    return {
        "code": digest(Path(__file__)),
        "training": config(data),
        "plan": digest(PLAN),
        "helper": signature(("compare_visible_repairs", "fit_stitch_address_table")),
        "codec": digest(Path("sewable/gen/stitch_program.py")),
    }


def run(data, root, first):
    out = root / "edge_balance/fit"
    if not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Private output required")
    out.mkdir(parents=True, exist_ok=True)
    record_json(out / "protocol.json", stamp(data))
    h = digest(out / "protocol.json")
    if not first and not (out / "first/done.json").is_file():
        raise ValueError("Pilot first")
    grams = defaultdict(lambda: np.zeros((8, 8)))
    small = 0

    def save(folder, n):
        d = out / folder
        d.mkdir(exist_ok=True)
        table = {k: model(g) for k, g in grams.items() if g[0, 0] >= 20}
        record_json(d / "models.json", table)
        record_json(
            d / "done.json",
            {
                "source": h,
                "n": n,
                "seams": table["all"]["n"],
                "floored": small,
                "models": digest(d / "models.json"),
            },
        )
        print(folder, n, table["all"]["n"], small, len(table), flush=True)

    for n, r in enumerate(records(data / "program.train.jsonl"), 1):
        if r["split"] != "train":
            raise ValueError("Wrong split")
        for group, x, f in extract(json.loads(target_of(r))):
            small += f
            gram = np.outer(x, x)
            for key in group:
                grams[key] += gram
        if n == 128:
            save("first", n)
            if first:
                return
        if n % 2000 == 0:
            print(n, flush=True)
    if n != 10000 or grams["all"][0, 0] != 301662:
        raise ValueError("Wrong training size")
    save("all", n)


def load(data, root):
    b = root / "edge_balance/fit"
    m = read(b / "all/done.json")
    if (
        read(b / "protocol.json") != stamp(data)
        or m["source"] != digest(b / "protocol.json")
        or m["models"] != digest(b / "all/models.json")
    ):
        raise ValueError("Training drift")
    return read(b / "all/models.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
