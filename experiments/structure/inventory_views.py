"""Cross-check single-view provenance and join only sealed development outcomes."""

import argparse
from pathlib import Path

import mate_image_features as images
from predict_stitch_program import digest, read

from experiments.structure import anonymous_gaps as gaps
from experiments.structure import grade_inventory as current

store = current.store
STUDY = "inventory_views"
SPEC = Path("docs/inventory-views.md")
ARCHIVES = {
    current.STUDY: "398991790f9dce3df002623bc5cfe773003b61f431af252c68a255cc07027b25",
    gaps.STUDY: "fc424e72dcbfd242775b305c889592ac8bb82e422c10ebee4f6bda02f6c9bddf",
}


def view(name):
    for k in ("front", "back"):
        if name.endswith(f"_{k}.png"):
            return k, name.removesuffix(f"_{k}.png")
    raise ValueError("Unknown view")


def roster(paired, features, tower, cells, split):
    rows = images.roster(paired, split)
    tags = [view(name) for _, name in rows]
    bases = {k: {b for v, b in tags if k == v} for k in ("front", "back")}
    blocks = 0
    for _, path in images.parts(cells, split, len(rows)):
        digests = {
            read((p / path.name).with_suffix(".json"))["renders"]
            for p in (cells, tower, features)
        }
        if len(digests) != 1:
            raise ValueError("Unpaired archived inputs")
        blocks += 1
    return [k for k, _ in tags], {
        "split": split,
        "n": len(rows),
        "blocks": blocks,
        "front": sum(k == "front" for k, _ in tags),
        "back": sum(k == "back" for k, _ in tags),
        "both": len(bases["front"] & bases["back"]),
    }


def evaluate(items, tag):
    result, gap = items
    if any(result[k] != gap[k] for k in ("novel", "unseen", "missing")):
        raise ValueError("Cohort drift")
    return {
        "view": tag,
        "novel": result["novel"],
        "missing": result["missing"],
        "counts_first": gap["reason"] == "counts",
        "scores": {
            k: {m: r[m] for m in ("incidence", "oriented", "full", "lookup", "named")}
            for k, r in result["results"].items()
        },
    }


def tables(rows, meta):
    records = []
    for g in ("all", "novel"):
        for k in ("front", "back"):
            sub = [r for r in rows if r["view"] == k and (g == "all" or r[g])]
            for arm in current.ARMS:
                diff = [
                    r["scores"][arm]["incidence"] - r["scores"]["joint"]["incidence"]
                    for r in sub
                ]
                records.append(
                    {
                        "group": g,
                        "view": k,
                        "arm": arm,
                        "n": len(sub),
                        "missing": sum(r["missing"] for r in sub),
                        "counts_first": sum(r["counts_first"] for r in sub),
                        "gained": diff.count(1),
                        "lost": diff.count(-1),
                        **{
                            m: sum(r["scores"][arm][m] for r in sub)
                            for m in sub[0]["scores"][arm]
                        },
                    }
                )
    return {"inventory_view_sources.csv": meta, "inventory_view_scores.csv": records}


def run(root, paired, features, tower, cells, full, published):
    cfg = images.protocol(paired)
    q = read(root / current.STUDY / "protocol.json")
    if (
        read(cells / "protocol.json") != cfg
        or read(tower / "protocol.json")["source"] != digest(cells / "protocol.json")
        or read(features / "protocol.json")["paired"] != cfg["paired"]
        or q["paired"] != cfg["paired"]
        or read(root / gaps.STUDY / "protocol.json")["paired"] != cfg["paired"]
    ):
        raise ValueError("Different render sources")
    meta = []
    for split in ("train", "val"):
        sides, counts = roster(paired, features, tower, cells, split)
        meta.append(counts)
    if len(sides) != 500:
        raise ValueError("Wrong population")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "paired": cfg["paired"],
        "modules": [digest(Path(m.__file__)) for m in (current, gaps, store, images)],
        "protocols": [digest(p / "protocol.json") for p in (features, tower, cells)],
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sides[i - 1]),
        lambda rows: tables(rows, meta),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "features", "tower", "cells"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
