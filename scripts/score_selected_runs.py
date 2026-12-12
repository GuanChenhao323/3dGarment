"""Replay selected candidates and separate image evidence from topology support."""

import argparse
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from score_joint_runs import effect
from score_visual_query import fidelity, reference
from seam_fragments import signature
from select_joint_runs import MODES
from solve_shared_lengths import groups
from summarize_visual_mates import interval, write

METHODS = ("plain", "joint", *MODES)
PAIRS = (
    ("nearest", "shifted"),
    ("centroid", "shift_centroid"),
    ("latent", "shift_latent"),
    ("prior", "joint"),
) + tuple((m, b) for m in ("nearest", "centroid", "latent") for b in ("prior", "joint"))
COLS = ("exact", "novel", "complete", "iou_ppm", "f1_ppm")


def replay(item, prior, pick, ref):
    v = {k: prior[k] for k in ("rank", "unseen", "plain", "joint")}
    ids = item["beams"].get("joint", [0])
    if (
        not prior["rank"] == item["rank"] == pick["rank"]
        or set(pick["picks"]) != set(MODES)
        or prior["selected"]["joint"] != ids[0]
        or any(i not in ids for i in pick["picks"].values())
    ):
        raise ValueError("Not a sealed candidate")
    v["choice"] = int(pick["supported"] >= 2)
    v["hit"] = prior["pool"]["joint"]["any"]
    v["supported"] = int(pick["supported"] > 0)
    ctx = None
    cache = {}
    for m, i in pick["picks"].items():
        if i not in cache:
            value = dict(prior["scores"][i])
            if "complete" not in value:
                if ctx is None:
                    ctx = reference(ref)
                value.update(fidelity(item["drawings"][i], *ctx))
            if value["exact"] > v["hit"]:
                raise ValueError("Out of pool")
            cache[i] = value
        v[m] = cache[i]
    return v


def summarize(rows):
    table = []
    tests = []
    subsets = list(groups(rows))
    if len(rows) == 500:
        subsets += [
            ("choice", [x for x in rows if x["choice"]]),
            (
                "distinguishable",
                [x for x in rows if x["choice"] and x["hit"] and not x["unseen"]],
            ),
        ]
    for tag, g in subsets:
        if not g:
            continue
        for m in METHODS:
            counts = {k: sum(x[m][k] for x in g) for k in COLS}
            for k in ("iou_ppm", "f1_ppm"):
                counts[k] = round(counts[k] / len(g))
            table.append(
                dict(
                    support=tag,
                    n=len(g),
                    method=m,
                    supported=sum(r["supported"] for r in g),
                    choice=sum(r["choice"] for r in g),
                    hit=sum(r["hit"] for r in g),
                    **counts,
                )
            )
        for a, b in PAIRS:
            d = np.array(
                [
                    [
                        (r[a][k] - r[b][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in COLS
                    ]
                    for r in g
                ]
            )
            for k, z, bounds in zip(COLS, d.T, interval(d), strict=True):
                tests.append(effect(tag, a, b, k, z, bounds))
    return table, tests


def run(paired, refs, draw, grade, select, out, first):
    from score_coupled_images import cohort

    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    sel = read(select / "protocol.json")
    lock = read(select / "done.json")
    beam = read(draw / "done.json")
    old = read(grade / "full/all/done.json")
    cfg = read(grade / "protocol.json")
    if (
        cfg["source"] != digest(draw / "protocol.json")
        or cfg["source"] != beam["source"]
        or sel["source"] != digest(draw / "done.json")
        or sel["code"] != digest(Path(__file__).with_name("select_joint_runs.py"))
        or lock["source"] != digest(select / "protocol.json")
        or sel["helpers"] != signature(sel["helpers"])
        or cfg["helpers"] != signature(cfg["helpers"])
        or cfg["refs"] != digest(refs)
        or cfg["code"] != digest(Path(__file__).with_name("score_joint_runs.py"))
        or old["source"] != digest(grade / "protocol.json")
        or sel["training"]["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Changed inputs")
    references = cohort(paired, refs)
    n = len(lock["rows"])
    if n not in (32, 500) or len(beam["files"]) != n or len(old["files"]) != n:
        raise ValueError("Missing designs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "selection": digest(select / "done.json"),
            "scores": digest(grade / "full/all/done.json"),
            "helpers": signature(
                (
                    "score_joint_runs",
                    "score_visual_query",
                    "score_coupled_images",
                    "summarize_visual_mates",
                    "solve_shared_lengths",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i in range(8 if first else n):
        name = f"case_{i+1:03d}.json"
        path = out / name
        src = grade / "full" / name
        if (
            digest(draw / name) != beam["files"][name]
            or digest(src) != old["files"][name]
            or read(src)["source"] != [old["source"], beam["files"][name]]
        ):
            raise ValueError("Unpaired archive")
        if not path.exists():
            v = replay(read(draw / name), read(src), lock["rows"][i], references[i])
            record_json(path, dict(**v, source=stamp))
        v = read(path)
        if v["source"] != stamp or v["rank"] != i + 1:
            raise ValueError("Wrong order")
        rows.append(v)
        files[name] = digest(path)
        if (i + 1) % 100 == 0:
            print("graded", i + 1, flush=True)
    dest = out / ("first" if first else "all")
    dest.mkdir(exist_ok=True)
    table, tests = summarize(rows)
    write(dest / "summary.csv", table)
    write(dest / "contrasts.csv", tests)
    record_json(dest / "done.json", {"source": stamp, "files": files})
    print("complete", len(rows), len(table), len(tests), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "grade", "select", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
