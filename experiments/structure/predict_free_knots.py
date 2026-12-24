"""Seal the generation-side corner-preserving subdivisions."""

import argparse
from pathlib import Path

from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json

from experiments.structure import predict_free_run_transfer as src
from experiments.structure import preserve_free_knots as alg

SPEC = Path("docs/preserve-free-knots.md")
STUDY = "predict_free_knots"
MODES = ("donor", "uniform", "longest")
PRED = "335819ab953db767765a393bf4bcd5968ea8878dbe06cd08af09be8e59e745b1"
base = src.base


def run(root, published):
    private(root)
    a = root / src.STUDY
    ff = src.prior.orig.bind(a, PRED)
    folder = root / "draw"
    idx = src.prior.orig.bind(folder, src.prior.DRAW)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "inputs": PRED,
        "vector": src.prior.DRAW,
        "fit": digest(Path(alg.__file__)),
        "curves": digest(Path(alg.fit.__file__)),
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
            proposal = checked(a, ff, i)
            if proposal["input"] != idx[f.name]:
                raise ValueError("Changed drawing")
            items = proposal["responses"]["geometry"]["requests"]
            p, q, _ = src.vector(case) if items else (None, None, None)
            obj = {
                "rank": i,
                "source": digest(out / "protocol.json"),
                "input": idx[f.name],
                "requests": len(items),
                "responses": {m: alg.predict(p, q, items, m) for m in MODES},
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
    for name in ("root",):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
