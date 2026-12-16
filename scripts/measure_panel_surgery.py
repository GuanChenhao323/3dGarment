"""Enumerate every training quadrilateral with alternate single and double seam connections."""

import argparse
import json
from pathlib import Path

from audit_jacket_support import TRAIN
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from decode_jacket_headers import folder
from direct_gather_mode import finish
from draw_port_stream import checked
from fuse_and_open import motifs, transform
from grade_jacket_headers import adjacency, sewn
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import decoded, structure

from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of


def trial(p, ops, indices):
    state, edit = transform(p, ops, *indices)
    x = {"state": state, "choice": list(indices)}
    if edit is None:
        return x
    q, new, mapping = edit
    if not adjacency(decoded(q)):
        raise ValueError("Did not obtain two double joins")
    x.update(
        drawing=q.to_json(),
        operations=new,
        transfer=list(mapping.items()),
        directed=int(all(residual(q, o) <= 3 for o in new)),
        special=sum(o[0] != "seam_equal" for o in new),
        order=sewn(decoded(q)),
    )
    return x


def summarize(rows):
    counts = []
    for tag in ("all", "source_clean"):
        g = [r for r in rows if tag == "all" or r["clean"]]
        items = [v for r in g for v in r["trials"]]
        ok = [t for t in items if t["state"] == "ok"]
        counts.append(
            dict(
                support=tag,
                designs=len(g),
                attempts=len(items),
                **{
                    key: sum(v["state"] == key for v in items)
                    for key in (
                        "direction_or_rule",
                        "shape_or_length",
                        "cut_failure",
                        "ok",
                    )
                },
                usable_sources=sum(
                    any(x["state"] == "ok" for x in r["trials"]) for r in g
                ),
                directed=sum(x["directed"] for x in ok),
                special=sum(x["special"] for x in ok),
                unique_order=len({compact(x["order"]) for x in ok}),
            )
        )
    return {"scores.csv": counts}


def run(study, root, first):
    data = study / "paired"
    path = data / "program.train.jsonl"
    meta = read(data / "paired.json")
    out = folder(root) / "surgery"
    support = folder(root) / "support"
    m, _ = inputs(support, "all", "audit_jacket_support")
    if (
        m["paired"] != digest(data / "paired.json")
        or meta["train"]["geometry"]["sha256"] != TRAIN
        or digest(path) != meta["train"]["program"]["sha256"]
    ):
        raise ValueError("Changed training data")
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "training": digest(path),
            "support": digest(support / "all/done.json"),
            "helpers": signature(
                (
                    "audit_jacket_support",
                    "audit_stitch_novelty",
                    "fuse_and_open",
                    "guard_cut_geometry",
                    "grade_jacket_headers",
                    "score_stitch_program",
                    "solve_local_seam_graph",
                    "stitch_topology",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "measure_panel_surgery")[1]
    rows = []
    saved = {}
    for i, r in enumerate(records(path), 1):
        text = target_of(r)
        choices = motifs(structure(json.loads(text)))
        if not choices:
            continue
        p, ops, _ = parse_output(text, "program")
        if choices != motifs(decoded(p)):
            raise ValueError("Stitch inventory changed")
        j = len(rows) + 1
        row = {
            "rank": j,
            "source": h,
            "train_rank": i,
            "design": r["design_id"],
            "clean": int(not failures(p) and all(residual(p, op) <= 3 for op in ops)),
            "trials": [trial(p, ops, pair) for pair in choices],
        }
        row = json.loads(compact(row))
        if pilot and j <= 8 and checked(out, pilot, j) != row:
            raise ValueError("Pilot changed")
        name = f"case_{j:03d}.json"
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
        if first and j == 8:
            break
    if first and len(rows) != 8 or not first and i != 10000:
        raise ValueError("Incomplete archive")
    finish(out, "first" if first else "all", saved, summarize(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
