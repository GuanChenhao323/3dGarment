"""Predict free-interval subdivisions from a second image drawing, without grades."""

import argparse
from pathlib import Path

from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from project_stitch_addresses import ERRORS, answers, parse_output

from experiments.structure import evaluate_walk as base
from experiments.structure import free_run_fit as alg
from experiments.structure import predict_generator_fallback as prior
from sewable.gen.stitch_program import compact

SPEC = Path("docs/free-run-transfer.md")
STUDY = "predict_free_run_transfer"
MODES = ("geometry", "uniform", "program", "shift")


def vector(raw):
    entry = raw["drawings"][raw["owners"]["joint"]]["entries"]["separate"]
    obj = entry["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    q = restore(p, **entry["solution"]["step"])
    return p, q, obj


def predict(raw, texts, i):
    p, q, _ = vector(raw)
    out = {}
    for m in MODES:
        if m == "uniform":
            reason, items = out["geometry"]["reason"], out["geometry"]["requests"]
        else:
            k = "program" if m == "program" else "geometry"
            j = i % 500 if m == "shift" else i - 1
            try:
                donor = parse_output(texts[k][j], k)[0]
            except ERRORS:
                donor = None
            reason, items = alg.suggest(p, donor)
        response = alg.change(p, q, items, m == "uniform")
        out[m] = {"reason": reason, "requests": items, **response}
    return out


def run(root, validation, published):
    private(root)
    _, texts, seal = answers(validation.parent / "paired", validation, False)
    if seal != prior.orig.DEVELOPMENT:
        raise ValueError("Different images")
    folder = root / "draw"
    idx = prior.orig.bind(folder, prior.DRAW)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "inputs": seal,
        "vector": prior.DRAW,
        "fit": digest(Path(alg.__file__)),
        "mapping": digest(Path(alg.geom.__file__)),
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Different run")
    for part, n in (("first", 8), ("all", 500)):
        if published:
            base.check(out, part)
        if part == "all":
            base.check(out, "first")
        files = {}
        for i in range(1, n + 1):
            f = out / f"case_{i:03d}.json"
            case = checked(folder, idx, i)
            obj = {
                "rank": i,
                "source": digest(out / "protocol.json"),
                "input": idx[f.name],
                "responses": predict(case, texts, i),
            }
            if not published and (part == "first" or i > 8):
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
    for name in ("root", "validation"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
