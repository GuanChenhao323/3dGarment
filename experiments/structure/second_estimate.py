"""Choose between sealed projections using only generated drawings and training lookups."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from paired_endpoint import PLAN, cohort, locked
from predict_stitch_program import collect, digest, read, record_json

from experiments.structure import partial_projection as src
from experiments.structure.predict_pinned_resize import bind
from sewable.check import runner

STUDY = "second_estimate"
SPEC = Path("docs/second-estimate.md")
ARMS = src.ARMS
base = src.base
writer = src.writer
AUX = {"geometry": "length", "program": "procedure"}
BLIND = "5b319379792ad0e2822a31f184f7730f7316b91abf19d2d8aefbb5af346c83ce"


def decide(own, stop, initial, final, alt):
    if not initial.shape == final.shape == alt.shape:
        raise ValueError("Different requests")
    f, m = [int(np.sum((initial <= 3) & (z > 3))) for z in (final, alt)]
    return {
        "cut": int(not own and bool(stop)),
        "advice": int(not own and (bool(stop) or m < f)),
        "introduced": f,
        "alternative": m,
        "guard": stop,
        "own": int(own),
    }


def apply(text, arm, item, x):
    if "invalid" in item:
        if x is not None:
            raise ValueError("Rejection drift")
        return None
    p = base.parse_output(text, arm)[0]
    q, ops = base.reconstruct(p, item["variants"], ARMS[arm])
    _, aux = base.reconstruct(p, item["variants"], AUX[arm])
    if [pair(*o[1:3]) for o in ops] != [pair(*o[1:3]) for o in aux]:
        raise ValueError("Different operands")
    u = x["minimum"]
    if u["choice"] == "mixed":
        z = src.restore(p, q, {tuple(k) for k in u["selected"]})
    else:
        z = {"raw": p, "projected": q}[u["choice"]]
    if (
        np.flatnonzero(src.errors(z, ops) > 3).tolist() != u["bad"]
        or int(sum(src.errors(q, ops) <= 3)) != x["after"]
        or len(ops) != x["n"]
    ):
        raise ValueError("Different coordinates")
    own = x["after"] == len(ops)
    return decide(
        own,
        "" if own else src.veto(q, p),
        *(src.errors(shape, aux) for shape in (p, q, z)),
    )


def run(val, adr, root, published):
    base.private(root)
    seal = locked(val / "graded.json", base.DEVELOPMENT)
    plan = locked(val / "plan.json", PLAN)
    data = locked(val / "inputs.json", plan["inputs"])
    cohort(data, "val", 500)
    proof = locked(val / "grade/protocol.json", seal["protocol"])
    texts = {}
    for j, k in enumerate(ARMS):
        spec, t = collect(val, k, data)
        if (
            spec != proof[k]
            or sha256(base.compact(t).encode()).hexdigest() != proof["texts"][j]
        ):
            raise ValueError("Wrong generator")
        texts[k] = t
    draw = adr / "inputs/generated"
    script, h = base.SOURCES["draw8"]
    if digest(draw / "all/done.json") != h:
        raise ValueError("Different projection")
    _, idx = base.inputs(draw, "all", script)
    parent = root / src.STUDY
    previous = bind(parent, BLIND)
    if read(parent / "protocol.json")["code"] != digest(Path(src.__file__)):
        raise ValueError("Different solver")
    stamp = {
        "parent": BLIND,
        "src": digest(Path(src.__file__)),
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "draw": h,
        "validation": base.DEVELOPMENT,
        "checker": digest(Path(runner.__file__)),
        "helpers": base.signature(
            (
                "paired8_transfer",
                "paired_endpoint",
                "predict_stitch_program",
                "grade_stitch_addresses",
                "solve_local_seam_graph",
                "score_stitch_program",
            )
        ),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Changed experiment")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            r = base.archive(draw, idx, i)
            if r["design"] != data["cases"][i - 1]["design_id"]:
                raise ValueError("Wrong input")
            row = base.archive(parent, previous, i)
            if row["input"] != idx[f"case_{i:03d}.json"]:
                raise ValueError("Unpaired archived prediction")
            arms = {
                k: apply(texts[k][i - 1], k, r["drawings"][k], row["arms"][k])
                for k in ARMS
            }
            rows.append(
                {"rank": i, "input": previous[f"case_{i:03d}.json"], "arms": arms}
            )
            if i % 25 == 0:
                print(i, flush=True)
        writer.save(out, part, rows, published)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "adr", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
