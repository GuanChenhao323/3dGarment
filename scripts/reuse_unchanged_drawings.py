"""Share immutable, identical case checkpoints between the original and conditional reruns."""

import argparse
import os
from pathlib import Path

from predict_stitch_program import digest, read, record_json


def verify(draft, rules):
    d = read(draft / "protocol.json")
    r = read(rules / "protocol.json")
    if (
        d["method"] != "joint"
        or d["pilot"]
        or r["pilot"]
        or digest(draft / "predictions.json") != d["predictions"]
        or digest(rules / "rules.json") != r["rules"]
        or r["drawing"] != digest(draft / "protocol.json")
    ):
        raise ValueError("Changed or incomplete drafts")
    return read(draft / "predictions.json"), read(rules / "rules.json")


def run(draw, rules, old, panels, score, shape, new, stage):
    names = ["old", "panels", "score", "shape"]
    src = [old, panels, score, shape]
    if not new.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    x, p = verify(draw, rules)
    y, q = verify(new / "draw", new / "rules")
    if not len(x) == len(y) == len(p) == len(q) == 500:
        raise ValueError("Incomplete study")
    anchor = read(old / "protocol.json")
    gen = read(panels / "protocol.json")
    s = read(score / "protocol.json")
    r = read(shape / "protocol.json")
    folder = Path(__file__).parent
    if (
        anchor["rules"] != digest(rules / "protocol.json")
        or anchor["rules"] != gen["rules"]
        or any(digest(Path(k)) != v for k, v in anchor["scripts"].items())
        or gen["code"] != digest(folder / "couple_image_drawings.py")
        or any(digest(folder / (k + ".py")) != v for k, v in gen["scripts"].items())
        or s["old"] != digest(old / "scores.csv")
        or s["panels"] != digest(panels / "protocol.json")
        or s["code"] != digest(folder / "score_coupled_images.py")
        or r["code"] != digest(folder / "rematch_coupled_images.py")
        or r["score"] != digest(score / "protocol.json")
        or r["draw"] != digest(draw / "protocol.json")
    ):
        raise ValueError("Different evaluation or generator")
    indices = [0, 1] if stage == "initial" else [2, 3]
    if stage == "final" and (
        read(new / "old/protocol.json")["paired"] != anchor["paired"]
        or read(new / "panels/protocol.json")["rules"]
        != digest(new / "rules/protocol.json")
    ):
        raise ValueError("Changed case universe")
    cases = []
    for i, (a, b, c, d) in enumerate(zip(x, y, p, q, strict=True), 1):
        if not i == a["rank"] == b["rank"] == c["rank"] == d["rank"]:
            raise ValueError("Invalid rank")
        if a != b or c != d:
            continue
        name = f"case_{i:03d}.json"
        h = [digest(src[j] / name) for j in indices]
        if stage == "final":
            keys = [digest(new / k / name) for k in names[:2]]
            if read(score / name)["hashes"] != keys or read(shape / name)[
                "hashes"
            ] != keys + [h[0]]:
                raise ValueError("Changed inputs to score or shape")
        cases.append({"rank": i, "hashes": h})
    record_json(
        new / ("reused_" + stage + ".json"),
        {
            "code": digest(Path(__file__)),
            "from": digest(rules / "protocol.json"),
            "to": digest(new / "rules/protocol.json"),
            "cases": cases,
        },
    )
    for j in indices:
        target = new / names[j]
        target.mkdir(exist_ok=True)
        for r0 in cases:
            name = f"case_{r0['rank']:03d}.json"
            path = target / name
            if not path.exists():
                os.link(src[j] / name, path)
            if digest(path) != r0["hashes"][indices.index(j)]:
                raise ValueError("Wrong checkpoint")
    print("shared", stage, len(cases), "changed", 500 - len(cases))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("draw", "rules", "old", "panels", "score", "shape", "new"):
        p.add_argument(k, type=Path)
    p.add_argument("stage", choices=["initial", "final"])
    run(**vars(p.parse_args()))
