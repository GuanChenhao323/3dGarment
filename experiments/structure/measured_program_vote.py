"""Train the same whole-program vote on measured requests and discard procedure labels."""

import argparse
import json
import math
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_program_vote as prev

pred = prev.pred
src = prev.src
store = prev.store
STUDY = "measured_program_vote"
SPEC = Path("docs/measured-program-vote.md")


def measured(x):
    a, b = x
    if abs(a - b) <= 1:
        return [0, 0]
    t = abs(math.log(max(a, 0.1) / max(b, 0.1)))
    gather = t >= math.log(1.1)
    return [
        1 + int(a < b) + 2 * int(gather),
        max(1.1, math.exp(t)) if gather else math.exp(t) - 1,
    ]


def measure(bank):
    return {
        key: [(i, x, [measured(u) for u in x]) for i, x, _ in values]
        for key, values in bank.items()
    }


def predict(text, item, bank):
    if "invalid" in item:
        return None
    g = json.loads(text)
    pool = bank.get(pred.key(g), [])
    if not pool:
        return {"support": 0}
    chosen, info = pred.vote(pool, pred.lengths(g))
    ops = pred.decode(g, chosen["whole"])
    base = pred.prior.unwrap(item, "length")["operations"]
    out = {"support": len(pool), "info": info}
    if pred.peers.canonical(ops) != pred.peers.canonical(base):
        out["solution"] = pred.peers.solve(src.parse_output(text, "geometry")[0], ops)
    return out


def run(root, val, adr, full, published):
    data = val.parent / "paired"
    raw, h = pred.load_bank(root, data)
    bank = measure(raw)
    del raw
    path = adr / "inputs/generated"
    script, expected = src.SOURCES["draw8"]
    meta, files = src.inputs(path, "all", script)
    cases, texts, source = src.answers(data, val, False)
    if not (
        digest(path / "all/done.json") == expected
        and meta["paired"] == digest(data / "paired.json")
        and read(path / "all_source.json") == {"source": source}
        and digest(path / "all_source.json") == files["all_source.json"]
    ):
        raise ValueError("Draft inputs")
    tag = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "archives": {},
        "draw": expected,
        "source": source,
        "bank": h,
        "module": digest(Path(pred.__file__)),
        "helpers": signature(
            (
                "paired8_transfer",
                "project_stitch_addresses",
                "paired_program_peers",
                "solve_local_seam_graph",
                "score_stitch_program",
            )
        ),
    }

    def process(i, items, sig):
        d = src.archive(path, files, i)
        if d["design"] != cases[i - 1]["design_id"]:
            raise ValueError("Unpaired drawing")
        return {
            "draw": files[f"case_{i:03d}.json"],
            "result": predict(
                texts["geometry"][i - 1], d["drawings"]["geometry"], bank
            ),
        }

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
