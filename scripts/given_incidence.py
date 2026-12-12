"""Privileged development control. Expose a named boundary graph, never coordinates or curves."""

import argparse
import json
from pathlib import Path

from audit_stitch_novelty import records
from draw_image_incidence import run as render
from predict_stitch_program import digest, read, record_json
from stitch_topology import structure

from sewable.gen.train import target_of


def strip(obj):
    sizes, seams = structure(obj)
    return {
        "status": "ok",
        "sizes": sizes,
        "stitches": [[list(a), list(b), int(f)] for a, b, f in seams],
    }


def run(paired, features, fit, out, prepare_only):
    cfg = read(fit / "protocol.json")
    path = paired / "geometry.val.jsonl"
    if (
        cfg["pilot"]
        or cfg["paired"] != digest(paired / "paired.json")
        or read(paired / "paired.json")["val"]["geometry"]["sha256"] != digest(path)
    ):
        raise ValueError("Expected frozen development set")
    vocabulary = {(k[1], len(k) - 2) for k in cfg["vocabulary"] if k[0] == "mask"}
    plans = []
    for i, r in enumerate(records(path), 1):
        if r["split"] != "val":
            raise ValueError("Validation only")
        graph = strip(json.loads(target_of(r)))
        if not set(graph["sizes"].items()) <= vocabulary:
            raise ValueError("Missing size in training")
        plans.append({"rank": i, "given": graph})
    if len(plans) != 500:
        raise ValueError("Wrong denominator")
    graph_dir = out / "given"
    graph_dir.mkdir(parents=True, exist_ok=True)
    record_json(graph_dir / "graphs.json", plans)
    record_json(
        graph_dir / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "fit": digest(fit / "protocol.json"),
            "source": digest(path),
            "graphs": digest(graph_dir / "graphs.json"),
            "privileged": "named_sizes_pairs_flip",
        },
    )
    print("prepared", len(plans), flush=True)
    if not prepare_only:
        render(paired, features, fit, graph_dir, out / "draw", False, "given")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "features", "fit", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--prepare-only", action="store_true")
    run(**vars(p.parse_args()))
