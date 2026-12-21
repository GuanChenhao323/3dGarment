"""Recompute choices from predictions alone for an independent policy check."""

import argparse
import json
from pathlib import Path

from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import choose_placement as chooser
from experiments.structure import draw_alternative as draw
from experiments.structure import evaluate_walk as base
from sewable.gen.stitch_program import compact

STUDY = "placement_choices"
DRAW = "d207ae5d918e953e74b2232b57cf6cab561e01cd7c31bdeba4a1454f93f75ba9"
SPEC = Path("docs/placement-choice.md")


def protocol(paired):
    return {
        "code": digest(Path(__file__)),
        "choice": digest(Path(chooser.__file__)),
        "plan": digest(SPEC),
        "heads": draw.stamp(paired),
        "draw": DRAW,
    }


def rows(root, paired, ids):
    folder = root / draw.STUDY
    if read(folder / "protocol.json") != draw.stamp(paired):
        raise ValueError("Changed weights")
    alt = draw.archive.old.verify(folder, DRAW)
    src = draw.archive.archives(root, paired)
    for i in ids:
        f, proof = draw.archive.source(src, i)
        r = checked(*alt, i)
        if proof != r["input"]:
            raise ValueError("Prediction pair drift")
        yield {
            "rank": i,
            "input": alt[1][f"case_{i:03d}.json"],
            "choice": chooser.choices(f, r["entry"]),
        }


def run(root, paired, first, published):
    private(root)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(paired)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    files = {}
    for i, r in zip(ids, rows(root, paired, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        if i % 50 == 0:
            print(i, flush=True)
    if not published:
        finish(out, part, files, {})
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
