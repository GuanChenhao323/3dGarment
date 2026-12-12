"""Check topology evidence after projection to the generator input width."""

import argparse
from pathlib import Path

import numpy as np
from mate_image_features import BLOCK, parts, validate
from predict_stitch_program import digest, read, record_json
from probe_frozen_vision import FIELDS, hits, keys, similarity
from score_joint_runs import effect
from seam_fragments import signature
from summarize_visual_mates import interval, write


def compare(train, query, original, ranked):
    n = len(query)
    controls = {k: original[k] for k in ("cells", "spatial")}
    all_ids = {
        **controls,
        "projected": ranked,
        "shift_projected": ranked[-1:] + ranked[:-1],
    }
    stats = {}
    for name, ids in all_ids.items():
        stats[name] = np.asarray(
            [hits(train, q, r) for q, r in zip(query, ids, strict=True)]
        )
    summary = [
        dict(method=k, n=n, **dict(zip(FIELDS, x.sum(0).tolist(), strict=True)))
        for k, x in stats.items()
    ]
    effects = []
    for name in ("cells", "spatial", "shift_projected"):
        delta = stats["projected"] - stats[name]
        for f, x, ci in zip(FIELDS, delta.T, interval(delta), strict=True):
            effects.append(effect("total", "projected", name, f, x, ci))
    return summary, effects


def run(paired, projected, probe, out, pilot):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    n, m = (128, 128) if pilot else (10000, 500)
    src = read(projected / "protocol.json")
    proof = read(projected / "done.json")
    bank = read(probe / "rankings.json")
    if (
        src["paired"] != digest(paired / "paired.json")
        or src["pilot"] != pilot
        or src["code"] != digest(Path(__file__).with_name("project_frozen_vision.py"))
        or src["helpers"] != signature(src["helpers"])
        or proof["source"] != digest(projected / "protocol.json")
        or bank["source"] != src["source"]
        or bank["code"] != digest(Path(__file__).with_name("probe_frozen_vision.py"))
        or bank["train"] != n
        or bank["val"] != m
        or read(probe / "results.json")["source"] != digest(probe / "rankings.json")
    ):
        raise ValueError("Unpaired projection")

    def load(split, count):
        rows = []
        for start, path in parts(projected, split, count):
            meta = path.with_suffix(".json")
            if (
                digest(meta) != proof["files"][path.name]
                or read(meta)["stamp"] != proof["source"]
            ):
                raise ValueError("Different input block")
            rows.append(validate(path, min(BLOCK, count - start)))
        return np.concatenate(rows)

    scores = similarity(load("train", n), load("val", m))
    ranked = np.argsort(-scores, axis=1, kind="stable")[:, :8].tolist()
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "rankings.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(projected / "done.json"),
            "control": digest(probe / "rankings.json"),
            "ids": ranked,
        },
    )
    summary, effects = compare(
        keys(paired, "train", n), keys(paired, "val", m), bank["ids"], ranked
    )
    write(out / "summary.csv", summary)
    write(out / "contrasts.csv", effects)
    rates = {row["method"]: row["exact"] for row in summary}
    decision = rates["projected"] > max(rates["cells"], rates["shift_projected"])
    record_json(
        out / "decision.json",
        {
            "source": digest(out / "rankings.json"),
            "counts": rates,
            "advance": decision and not pilot,
        },
    )
    print("complete", n, m, rates, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "projected", "probe", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--pilot", action="store_true")
    run(**vars(ap.parse_args()))
