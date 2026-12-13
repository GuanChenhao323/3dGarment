"""Choose a full blind path by expected multiset overlap with its other completions."""

import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_live_address import selected
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from read_seam_neighborhoods import descriptors
from score_anonymous_beam import shape
from seam_fragments import signature

ARMS = ("mean", "pair", "neighbor")


def bags(graph):
    sizes, edges = graph
    if not edges:
        raise ValueError("Empty sewing graph")
    simple = Counter()
    deep = Counter()
    for a, b in descriptors(sizes, edges):
        simple[min(a[0], b[0])] += 1
        deep[min(a, b)] += 1
    return simple, deep


def vote(seq, scores):
    if not seq or len(seq) != len(scores):
        raise ValueError("Expected one score per completion")
    support = [Fraction(0) for _ in seq]
    for i, x in enumerate(seq):
        for j in range(i):
            y = seq[j]
            f = Fraction(2 * sum((x & y).values()), sum(x.values()) + sum(y.values()))
            support[i] += f
            support[j] += f
    choice = max(range(len(seq)), key=lambda i: (support[i], scores[i], -i))
    return choice, [float(v / max(1, len(seq) - 1)) for v in support]


def select(block):
    native = selected(block)
    beam = block["beam"]
    if native is None:
        if beam:
            raise ValueError("Dropped prediction")
        return {"picks": dict.fromkeys(ARMS), "support": {}}
    scores = [r["logp"] / len(r["actions"]) for r in beam]
    options = [bags(shape(r["actions"])) for r in beam]
    picks = {"mean": block["picks"]["mean"]}
    support = {}
    for k, seq in zip(ARMS[1:], zip(*options, strict=True), strict=True):
        picks[k], support[k] = vote(seq, scores)
    return {"picks": picks, "support": support}


def run(pred, out, first):
    meta, h = inputs(pred, "all", "predict_completed_pairs")
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "paired": meta["paired"],
            "input": digest(pred / "all/done.json"),
            "helpers": {
                **meta["helpers"],
                **signature(
                    (
                        "predict_completed_pairs",
                        "read_seam_neighborhoods",
                        "score_anonymous_beam",
                        "draw_live_address",
                    )
                ),
            },
        },
    )
    pilot = {} if first else inputs(out, "first", "select_beam_medoid")[1]
    stamp = digest(out / "protocol.json")
    files = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        src = checked(pred, h, i)
        row = {"rank": i, "source": stamp, "input": h[f], **select(src["plain"])}
        record_json(out / f, row)
        files[f] = digest(out / f)
        if not first and i <= 8 and files[f] != pilot[f]:
            raise ValueError("Pilot changed")
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pred", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
