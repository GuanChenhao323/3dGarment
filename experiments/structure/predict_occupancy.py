"""Seal anonymous lists of insertions and removals before using any edit budget."""

import argparse
import json
from itertools import islice
from pathlib import Path

from audit_stitch_novelty import records
from paired_endpoint import DEVELOPMENT, locked
from predict_stitch_program import digest, read, record_json
from project_stitch_addresses import answers
from score_stitch_program import parse_output
from seam_fragments import signature
from select_by_draft import draft
from stitch_topology import decoded, structure

from experiments.structure import draw_supervision as store
from experiments.structure import occupancy_distance as cost
from experiments.structure import occupancy_ranking as model
from sewable.gen.train import target_of

check = cost.check
SPEC = Path("docs/occupancy-ranking.md")
STUDY = "occupancy_proposals"
FIT = "occupancy_fit"
ARMS = ("geometry", "program")


def features(p):
    points = {}
    for k, panel in p.panels.items():
        edges = panel.endpoints
        after = dict(edges)
        i = edges[0][0]
        ring = []
        for _ in edges:
            ring.append(tuple(map(float, panel.vertices[i])))
            i = after[i]
        check(i == edges[0][0] and all(len(v) == 2 for v in ring))
        points[k] = ring
    return points


def train(data, n):
    src = data / "geometry.train.jsonl"
    check(digest(src) == read(data / "paired.json")["train"]["geometry"]["sha256"])
    reader = model.Reader()
    ids = set()
    for row in islice(records(src), n):
        check(row["split"] == "train" and row["task"] == "img2pat")
        ids.add(row["design_id"])
        g = json.loads(target_of(row))
        reader.add(structure(g), {k["name"]: k["verts"] for k in g["panels"]})
    check(len(ids) == n)
    print(n, reader.table[()], reader.sewn[()], flush=True)
    return {
        "n": n,
        "counts": [
            [list(k), v, reader.sewn[k]] for k, v in sorted(reader.table.items())
        ],
    }


def predict(i, reader, texts):
    result = {}
    for arm in ARMS:
        text = texts[arm][i - 1]
        data = draft(text, arm)
        if data is None:
            result[arm] = None
            continue
        p = parse_output(text, arm)[0]
        check(decoded(p) == data)
        result[arm] = reader.rank(data, features(p))
    return {"lists": result}


def run(root, val, fit, full, published):
    store.old.private(root)
    data = val.parent / "paired"
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": digest(data / "paired.json"),
        "modules": [digest(Path(k.__file__)) for k in (model, store, cost)],
        "helpers": signature(
            (
                "audit_stitch_novelty",
                "project_stitch_addresses",
                "select_by_draft",
                "score_stitch_program",
                "stitch_topology",
                "predict_stitch_program",
                "paired_endpoint",
            )
        ),
    }
    folder = root / FIT
    if fit:
        path = folder / ("all" if full else "first")
        if full:
            check(read(folder / "first/done.json")["tag"] == tag)
        if not published:
            path.mkdir(parents=True, exist_ok=True)
        rec = {"tag": tag, **train(data, 10000 if full else 128)}
        if not published:
            record_json(path / "done.json", rec)
        check(rec == read(path / "done.json"))
        print(FIT, digest(path / "done.json"), flush=True)
        return
    f = folder / "all/done.json"
    rec = read(f)
    check(rec["tag"] == tag and rec["n"] == 10000)
    reader = model.Reader()
    for k, n, y in rec["counts"]:
        reader.table[tuple(k)] = n
        reader.sewn[tuple(k)] = y
    locked(val / "graded.json", DEVELOPMENT)
    _, texts, source = answers(data, val, False)
    store.stage(
        root,
        STUDY,
        {
            **tag,
            "validation": DEVELOPMENT,
            "source8": source,
            "fit": digest(f),
            "archives": {},
        },
        full,
        published,
        lambda i, items, sig: predict(i, reader, texts),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val"):
        p.add_argument(k, type=Path)
    for k in ("fit", "full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
