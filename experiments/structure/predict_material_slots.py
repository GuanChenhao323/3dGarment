"""Predict and seal adaptive material slots without reference access."""

import argparse
import json
from pathlib import Path

import numpy as np
import scipy
from direct_gather_mode import finish
from draw_port_stream import checked
from fit_stitch_address_table import config
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from experiments.structure import cross_draft_choice as choice
from experiments.structure import evaluate_walk as base
from experiments.structure import material_slots as model
from experiments.structure.paired_walk import shell
from experiments.structure.study_merge_stars import index
from sewable.gen.stitch_program import compact

SPEC = Path("docs/learn-material-values.md")
SETS = {"smoke": (128, 8), "train": (8000, 2000), "development": (10000, 500)}
STUDY = "material_slots"


def stamp(paired, features, split):
    cfg = config(paired)
    if (
        cfg["paired"] != model.PAIRING
        or digest(features / "done.json") != model.FEATURES
    ):
        raise ValueError("Unpaired features")
    if (
        digest(paired / "geometry.train.jsonl")
        != read(paired / "paired.json")["train"]["geometry"]["sha256"]
    ):
        raise ValueError("Unpaired layouts")
    return {
        "model": digest(Path(model.__file__)),
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "training": cfg,
        "feature": model.FEATURES,
        "split": split,
        "sizes": list(SETS[split]),
        "original": choice.fields.PRED,
        "ports": choice.PRED,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "helpers": signature(
            (
                "prepare_anonymous",
                "fit_stitch_address_table",
                "visual_gather_votes",
                "probe_mate_length",
                "mate_image_features",
                "draw_port_stream",
            )
        ),
        "impl": [digest(Path(m.__file__)) for m in (base, model.core, choice)],
    }


def queries(paired, root, split, count):
    n, _ = SETS[split]
    if split != "development":
        for i, key, g in base.rows(paired, "geometry", n, n + count):
            yield i - n, key, shell(g), None
        return
    plans = root / "cross_draft_contact_v2/execute"
    pred = root / "cross_draft_fields/execute"
    f = index(plans, choice.fields.PRED)
    files = index(pred, choice.PRED)
    for i in range(1, count + 1):
        item = checked(plans, f, i)["first"]
        r = checked(pred, files, i)
        if r["input"] != f[f"case_{i:03d}.json"]:
            raise ValueError("Graph mismatch")
        yield i, files[f"case_{i:03d}.json"], item["graph"], r["commands"]


def validate(offers, out):
    original = [x for x, y in offers]
    for m, row in out.items():
        slots = row["slots"]
        if (
            (m != "free" and len(slots) > 2)
            or (m == "gg" and any(k != "gather" for k, v in slots))
            or (m == "eg" and len({k for k, v in slots}) != len(slots))
        ):
            raise ValueError("Slot budget")
        if {b for b in row["binding"] if b >= 0} != set(range(len(slots))):
            raise ValueError("Unused slot")
        for pair, v, b in zip(offers, row["ops"], row["binding"], strict=True):
            if b == -1:
                if v not in pair:
                    raise ValueError("Unknown offer")
            elif (
                b < 0
                or not v
                or v[:2] not in [x[:2] for x in pair if x]
                or [v[0], v[2]] != slots[b]
            ):
                raise ValueError("Illegal assignment")
    if out["ordinal"]["ops"] != original or out["port"]["ops"] != [
        v for _, v in offers
    ]:
        raise ValueError("Baseline changed")


def predict(paired, features, root, split, count):
    n, test = SETS[split]
    train, q = model.features(features, n, test)
    lookup, groups, total = model.fit(paired, n)
    print("fit", split, n, total, len(groups), flush=True)
    batch = []
    for i, key, g, old in queries(paired, root, split, count):
        a, keys = model.prepare(g, lookup, groups)
        if old is not None and a != old["ordinal"]:
            raise ValueError("Ordinal replay")
        b = old["port_whole"] if old is not None else a
        batch.append(
            {
                "rank": i,
                "input": key,
                "graph": base.fingerprint(g),
                "offers": [[x, y] for x, y in zip(a, b, strict=True)],
                "keys": keys,
                "scores": {},
            }
        )
    if len(batch) != count:
        raise ValueError("Missing queries")
    model.score_bank(batch, train, q, groups)
    for r in batch:
        out = model.decode(r)
        validate(r["offers"], out)
        yield {k: r[k] for k in ("rank", "input", "graph")} | {
            "supported": len(r["scores"]),
            "results": out,
        }


def archive(folder, split, first, published, metadata, stream, summary):
    if first and published:
        raise ValueError("Publish full only")
    folder.mkdir(exist_ok=True, parents=True)
    part = "first" if first else "all"
    if first:
        record_json(folder / "protocol.json", metadata)
    else:
        base.check(folder, "first")
        if read(folder / "protocol.json") != metadata:
            raise ValueError("Protocol changed")
    if published:
        base.check(folder, part)
    source = digest(folder / "protocol.json")
    count = 8 if first else SETS[split][1]
    files = {}
    rows = []
    for i, r in zip(range(1, count + 1), stream, strict=True):
        if i != r["rank"]:
            raise ValueError("Rank drift")
        obj = json.loads(compact({**r, "source": source}))
        f = folder / f"case_{i:03d}.json"
        if published or not first and i <= 8:
            if read(f) != obj:
                raise ValueError(f"Prediction drift at {i}")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        if summary:
            rows.append(r)
        if i % 500 == 0:
            print(i, flush=True)
    tables = summary(rows, split) if summary and not first else {}
    if not published:
        finish(folder, part, files, tables)
    if tables:
        from check_plan_evidence import render

        for k, v in tables.items():
            f = folder / part / k
            if (
                f.read_bytes() != render(v)
                or published
                and Path("reports", k).read_bytes() != render(v)
            ):
                raise ValueError("Summary drift")
            print(k, digest(f))
    print(split, part, digest(folder / part / "done.json"), flush=True)


def run(root, paired, features, split, first, published):
    private(root)
    archive(
        root / STUDY / split / "predict",
        split,
        first,
        published,
        stamp(paired, features, split),
        predict(paired, features, root, split, 8 if first else SETS[split][1]),
        None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "features"):
        p.add_argument(k, type=Path)
    p.add_argument("split", choices=SETS)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
