"""Predict instructions directly from the generated 8B loops and stitch operands."""

import argparse
import json
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from paired_endpoint import DEVELOPMENT
from paired_program_peers import DRAW
from predict_stitch_program import digest, read
from project_stitch_addresses import ARMS, answers

from experiments.structure import incident_transfer as reader
from sewable.gen.stitch_program import expand

STUDY = "incident_free"
SPEC = Path("docs/incident-free.md")
REFIT = "4b3f937a87ded56dff9f1e541e60afbd00f4a9c9f9c0086bbddc3e371b3055cf"
store = reader.store


def predict(obj, readers):
    sizes = {p["name"]: len(p["edges"]) for p in obj["panels"]}
    seams = [(tuple(a), tuple(b), f) for a, b, f in obj["stitches"]]
    x = torch.from_numpy(reader.model.features(sizes, seams))
    graph = {
        "panels": [{"name": k, "edges": [0] * n} for k, n in sizes.items()],
        "stitches": obj["stitches"],
        "meta": {"n_panels": len(sizes), "n_stitches": len(seams)},
    }
    if not seams:
        return {a: [] for a in readers}
    out = {}
    for m, v in readers.items():
        ops = reader.evidence(x, m, v)[0]
        out[m] = sorted(expand(graph, ops), key=lambda s: pair(*s[1:3]))
    return out


def run(root, paired, val, adr, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    readers = reader.restore(root, REFIT)
    path = adr / "inputs/generated"
    q = val.parent / "paired"
    cases, texts, seal = answers(q, val, False)
    record = read(root / reader.training.STUDY / "protocol.json")
    if not (
        seal == DEVELOPMENT
        and digest(path / "all/done.json") == DRAW
        and digest(paired / "paired.json") == record["training"]["paired"]
        and read(q / "paired.json")["train"]["program"]["sha256"]
        == record["training"]["source"]
        and digest(q / "geometry.val.jsonl") == digest(paired / "geometry.val.jsonl")
    ):
        raise ValueError("Different training or development inputs")
    _, index = inputs(path, "all", "project_stitch_addresses")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "reader": digest(Path(reader.__file__)),
        "fit": REFIT,
        "archive": DRAW,
        "validation": seal,
        "paired": digest(paired / "paired.json"),
        "archives": {},
    }

    def process(i, items, sig):
        d = checked(path, index, i)
        if d["design"] != cases[i - 1]["design_id"]:
            raise ValueError("Wrong drawing")
        outputs = {}
        for arm in ARMS:
            if "invalid" in d["drawings"][arm]:
                outputs[arm] = None
            else:
                outputs[arm] = predict(json.loads(texts[arm][i - 1]), readers)
        return {"drawing": index[f"case_{i:03d}.json"], "outputs": outputs}

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "val", "adr"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
