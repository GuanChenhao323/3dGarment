"""Fit the acceptance models using only the sealed auxiliary training suffix."""

import argparse
import json
from collections import Counter
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from audit_stitch_novelty import records
from grade_conditional_links import tally
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from stitch_topology import structure

from experiments.structure import acceptance_features as scoring
from sewable.gen.train import target_of

draw = scoring.draw
fit = draw.fit
STUDY = "heldout_acceptance"
SPEC = Path("docs/heldout-acceptance.md")


def labels(row, target):
    def score(v):
        return tally(v, target, [])["incidence"]

    base = score(row["height"])
    menu = row["menu"]
    return base, ([] if menu is None else [score(v) for v in menu["plans"]])


def recheck(m, s, raw, z, row, lookup):
    height, menu = row["height"], row["menu"]
    if menu is not None:
        old = s.offsets[:-1] + np.asarray(height["picks"])
        pooled = draw.pred.pool(s, z.astype(float))
        values = {k: float(pooled[j]) for k, j in lookup.items()}
        actions = draw.pred.rank(
            m["actions"], s.keys, set(height["slots"]), s.classes[old], values
        )
        if (
            actions != menu["order"]["whole"]
            or sorted(actions[:3]) != menu["choices"]
            or len(menu["plans"]) != len(menu["choices"])
        ):
            raise ValueError("Held-out menu drift")
    return scoring.features(s, m["bank"], height, menu, raw, z)


def run(root, paired, receipt, first):
    fit.reg.private(root)
    torch.set_num_threads(1)
    m, s, raw, z, model = draw.batch(root, first)
    part = "first" if first else "all"
    source = root / draw.STUDY / part
    protocol = read(source.parent / "protocol.json")
    done = read(source / "done.json")
    refs = paired / "geometry.train.jsonl"
    cfg = read(root / fit.STUDY / "protocol.json")
    if not (
        digest(source / "done.json") == receipt
        and done["model"] == model
        and done["source"] == digest(source.parent / "protocol.json")
        and protocol["code"] == digest(Path(draw.__file__))
        and cfg["paired"] == digest(paired / "paired.json")
        and read(paired / "paired.json")["train"]["geometry"]["sha256"] == digest(refs)
        and len(done["files"]) == len(raw)
    ):
        raise ValueError("Input drift")
    out = root / STUDY
    path = out / part
    path.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "spec": digest(SPEC),
            "layouts": done["source"],
            "paired": cfg["paired"],
            "features": digest(Path(scoring.__file__)),
            "helpers": signature(
                (
                    "grade_conditional_links",
                    "score_anonymous_beam",
                    "audit_sewn_order",
                    "score_prefix_beam",
                    "stitch_topology",
                    "decode_regional_programs",
                    "plan_typed_links",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    if not first and read(out / "first/done.json")["source"] != h:
        raise ValueError("Pilot drift")
    lookup = {
        (int(g), int(c)): j
        for j, (g, c) in enumerate(zip(s.groups, s.classes, strict=True))
    }
    prefix = set()
    ids = set()
    rows = []
    y = []
    stats = Counter()
    history = []
    for rank, ref in enumerate(islice(records(refs), m["end"]), 1):
        if ref["split"] != "train" or ref["task"] != "img2pat" or ref["id"] in ids:
            raise ValueError("Unexpected record")
        ids.add(ref["id"])
        if rank <= m["n"]:
            prefix.add(ref["design_id"])
            continue
        i = rank - m["n"] - 1
        file = source / f"case_{i + 1:04d}.json"
        q = read(file)
        if not (
            digest(file) == done["files"][file.name]
            and q["rank"] == rank
            and q["model"] == model
            and q["source"] == done["source"]
        ):
            raise ValueError("Unpaired draw")
        items = recheck(m, s, raw[i], z[i], q, lookup)
        truth = structure(json.loads(target_of(ref)))
        base, scores = labels(q, truth)
        stats["overlap"] += int(ref["design_id"] in prefix)
        stats["n"] += 1
        stats["valid"] += int("actions" in q["height"])
        stats["base"] += base
        stats["available"] += max([base, *scores])
        stats["attempts"] += len(scores)
        stats["compiled"] += len(items)
        stats["no_option"] += int(not items)
        if q["menu"]:
            for r in q["menu"]["plans"]:
                if r.get("failure"):
                    stats[r["failure"]] += 1
        outcomes = [scores[r["id"]] - base for r in items]
        y.extend(outcomes)
        rows.extend(items)
        history.append(
            {
                "rank": rank,
                "id": ref["id"],
                "height": base,
                "scores": scores,
                "valid": [r["id"] for r in items],
            }
        )
    if len(history) != len(raw):
        raise ValueError("Missing suffix")
    stats.update({"loss": y.count(-1), "tie": y.count(0), "gain": y.count(1)})
    print(dict(stats), flush=True)
    models = {} if first else {k: scoring.fit(rows, y, k) for k in scoring.POLICIES}
    record_json(path / "outcomes.json", history)
    record_json(
        path / "done.json",
        {
            "source": h,
            "receipt": receipt,
            "outcomes": digest(path / "outcomes.json"),
            "stats": dict(stats),
            "models": models,
        },
    )
    print(STUDY, part, digest(path / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("paired", type=Path)
    p.add_argument("receipt")
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
