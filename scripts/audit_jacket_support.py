"""Count support for jacket connectivity in the frozen 8B training targets without images."""

import argparse
import json
from collections import Counter
from itertools import islice
from pathlib import Path

from audit_stitch_novelty import records
from decode_jacket_headers import folder
from direct_gather_mode import finish
from grade_jacket_headers import adjacency
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from stitch_topology import structure

from sewable.gen.train import target_of

TRAIN = "48cb375961b2c0e40f0818f3e0f25f0adbc754b6a2c0c35d6847ef46c0e0694f"
VAL = "d69f60c5fab8e9bc36aa9806ced52b777949ff453c0bb4ffb538affca6be8a3b"


def features(graph):
    panels, joins = graph
    n = len(panels)
    m = len(joins)
    degree = Counter(x[0] for a, b, _ in joins for x in (a, b))
    three = n == 3
    both = three and m == 4
    return {
        "two": int(n == 2),
        "two_two": int(n == 2 and m == 2),
        "three": int(three),
        "three_four": int(both),
        "degrees": int(both and sorted(degree.values()) == [2, 2, 4]),
        "jacket_graph": int(adjacency(graph)),
        "self_edge": int(both and any(a[0] == b[0] for a, b, _ in joins)),
        "missing_panel": int(both and len(degree) < 3),
    }


def run(study, root, first):
    out = folder(root) / "support"
    out.mkdir(exist_ok=True)
    data = study / "paired"
    meta = read(data / "paired.json")
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "paired": digest(data / "paired.json"),
            "helpers": signature(
                (
                    "audit_stitch_novelty",
                    "stitch_topology",
                    "grade_jacket_headers",
                    "decode_jacket_headers",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    seen = set()
    files = {}
    for split, n, sha in (("train", 10000, TRAIN), ("val", 500, VAL)):
        paths = [data / f"{a}.{split}.jsonl" for a in ("geometry", "program")]
        if (
            digest(paths[0]) != sha
            or meta[split]["geometry"]["sha256"] != sha
            or digest(paths[1]) != meta[split]["program"]["sha256"]
        ):
            raise ValueError("Changed training or development archive")
        group = []
        pairs = zip(*(records(p) for p in paths), strict=True)
        for j, (a, b) in enumerate(islice(pairs, 8) if first else pairs, 1):
            if (
                a["design_id"] in seen
                or a["split"] != split
                or a["task"] != "img2pat"
                or any(
                    a[k] != b[k]
                    for k in ("design_id", "garment_id", "task", "images", "split")
                )
            ):
                raise ValueError("Wrong pair")
            seen.add(a["design_id"])
            x, y = (json.loads(target_of(v)) for v in (a, b))
            if any(x[k] != y[k] for k in ("panels", "stitches")):
                raise ValueError("Different geometries")
            values = features(structure(x))
            group.append((a["design_id"], values))
            if j == 8:
                name = f"{split}_pilot.json"
                if not first and not (out / name).is_file():
                    raise ValueError("Pilot missing")
                record_json(
                    out / name, {"source": stamp, "rows": [list(r) for r in group]}
                )
                files[name] = digest(out / name)
        if len(group) != (8 if first else n):
            raise ValueError("Wrong cohort size")
        if not first:
            name = f"{split}.json"
            record_json(out / name, {"source": stamp, "rows": [list(r) for r in group]})
            files[name] = digest(out / name)
        rows.append(
            dict(
                split=split,
                n=len(group),
                **{k: sum(r[k] for _, r in group) for k in group[0][1]},
            )
        )
    finish(out, "first" if first else "all", files, {"scores.csv": rows})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
