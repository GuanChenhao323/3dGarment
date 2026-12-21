"""Recover actual image cells and unprojected quadrants using pinned render identities."""

import argparse
import json
from pathlib import Path

import numpy as np
from direct_gather_mode import finish
from mate_image_features import parts, validate
from paired_endpoint import locked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_quadrant_plans import regions

from experiments.structure import conditional_contact_images as x
from experiments.structure import evaluate_walk as base
from sewable.gen.stitch_program import compact

SPEC = Path("docs/contact-image-channels.md")
STUDY = "spatial_contacts"
ARMS = ("cells", "quadrants", "combined")
TOWER = "082acfdc64ea80de8543a7220d183ecff69f0ac9eed7d45ca6db57de2c44bd15"
CELLS = "6c22c80336afd66f4e17add35f7d9649d365f188561ae069075d27e4bd72d5c3"


def load(features, tower, cells, n, smoke):
    manifest = locked(features / "done.json", x.FEATURES)
    projected = locked(features / "protocol.json", manifest["source"])
    frozen = locked(tower / "done.json", TOWER)
    origin = locked(tower / "protocol.json", frozen["source"])
    raw = locked(cells / "protocol.json", CELLS)
    if (
        projected["source"] != TOWER
        or origin["source"] != CELLS
        or raw["paired"] != x.PAIRING
        or raw["code"] != projected["helpers"]["mate_image_features"]
        or raw["width"] != 1440
    ):
        raise ValueError("Incompatible feature provenance")
    grids = []
    towers = []
    for split, total in (("train", n), ("val", 500)):
        buf = []
        for i, path in parts(cells, split, total):
            if smoke and split == "val" and i:
                break
            info = locked(
                (features / path.name).with_suffix(".json"),
                manifest["files"][path.name],
            )
            if info["renders"] != read(path.with_suffix(".json"))["renders"]:
                raise ValueError("Wrong image ordering")
            buf.append(validate(path, min(128, total - i)))
        amount = 16 if smoke and split == "val" else total
        grids.append(np.concatenate(buf)[:amount])
        towers.append(
            regions(tower, features, split, total).reshape(total, -1)[:amount]
        )

    def standard(parts):
        a = np.concatenate(parts).astype(float)
        return ((a - a[:n].mean(0)) / a[:n].std(0).clip(0.01)).clip(-5, 5)

    return standard(grids), standard(towers)


def fit(xs, train):
    scores = {m: [] for m in ARMS}
    for local in (True, False):
        k = None
        for m, data, bands in zip(ARMS[:2], xs, (6, 4), strict=True):
            print("fit", m, local, len(data), flush=True)
            a = x.kernel(data, bands if local else 1)
            scores[m].append(x.learn(a, *train, local))
            if k is None:
                k = a
            else:
                k += a
            del a
        k *= 0.5
        print("fit combined", local, flush=True)
        scores["combined"].append(x.learn(k, *train, local))
        del k
    return scores


def run(features, root, paired, tower, cells):
    private(root)
    path = root / STUDY / "execute"
    path.mkdir(parents=True, exist_ok=True)
    stamp = {
        "source": x.protocol(paired, features),
        "cells": CELLS,
        "tower": TOWER,
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "helpers": signature(("train_quadrant_plans", "extract_frozen_vision")),
    }
    files = x.draw.archives(root, paired)
    for n in (128, 10000):
        smoke = n == 128
        train = x.training(paired, n)
        features_by_source = load(features, tower, cells, n, smoke)
        scores = fit(features_by_source, train)
        if smoke:
            for i in range(16):
                for modes in scores.values():
                    for g in x.decode(
                        i, *train[:2], *modes, (set(), x.Counter()), 16
                    ).values():
                        x.unpack(g)
            print("smoke ok", flush=True)
    record_json(path / "protocol.json", stamp)
    for part, ids in (("first", PILOT), ("all", range(1, 501))):
        saved = {}
        if part == "all":
            base.check(path, "first")
        for i in ids:
            p = x.draw.plans(files, i)["source"]
            graph = x.sizes(x.draw.study.named(p))
            proposals = {
                m: x.decode(i - 1, *train[:2], *scores[m], graph, 500) for m in ARMS
            }
            f = path / f"case_{i:03d}.json"
            row = json.loads(
                compact(
                    {
                        "rank": i,
                        "graphs": proposals,
                        "input": files[1][1][f.name],
                        "source": digest(path / "protocol.json"),
                    }
                )
            )
            if part == "all" and i in PILOT:
                if read(f) != row:
                    raise ValueError("Pilot drift")
            else:
                record_json(f, row)
            saved[f.name] = digest(f)
        finish(path, part, saved)
        print(part, digest(path / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "tower", "cells"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
