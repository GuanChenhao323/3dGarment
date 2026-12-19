"""Seal co-occurrence programs on nine original autonomous plans."""

import argparse
from pathlib import Path

import numpy as np
import torch
from audit_ordered_amounts import inventory
from compare_vertex_transfer import inputs
from draw_forest_programs import batch
from draw_port_stream import checked
from fit_bundle_axis import load_fit
from grade_interval_neighbors import SEALED
from grade_tied_bundles import SEALED as TIED
from joint_occurrences import POLICIES, align, choose, weights
from local_choices import FROZEN
from plan_conditional_links import private
from predict_bundle_axis import addresses
from predict_interval_neighbors import load_models
from predict_stitch_program import digest, read
from predict_tied_bundles import SOURCES, plans
from seam_fragments import signature
from tied_bundles import emit, ranges
from train_interval_neighbors import slices
from train_pair_readout import backbone

SPEC = Path("docs/joint-occurrences.md")
INPUTS = {**SOURCES, "tied_predictions": "predict_tied_bundles"}


@torch.no_grad()
def run(features, data, serial, plain, root, first, replay):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, train = backbone(features, data, serial, plain, "train")
    _, q, cfg = backbone(features, data, serial, plain, "val")
    src = {k: inputs(root / k, "all", v) for k, v in INPUTS.items()}
    origins = {k: digest(root / k / "all/done.json") for k in src}
    fit = root / "typed_fit/all/done.json"
    m = read(fit)
    t, emb, fits = load_models(root, data, train, x, q, m)
    blind = src["interval_predictions"][0]
    prior = src["tied_predictions"][0]
    if (
        tuple(origins.values()) != (*FROZEN, SEALED, TIED)
        or not fits == blind["fits"] == prior["fits"]
        or not cfg["paired"] == train["paired"] == blind["paired"]
        or digest(fit) != src["typed_draw"][0]["fit"]
    ):
        raise ValueError("Changed input")
    obs = dict(slices(t))
    opts = inventory(m, load_fit(root, data, cfg))
    domains = ranges(opts, m)
    aligned = {}
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "origin": origins,
        "fits": fits,
        "paired": cfg["paired"],
        "helpers": signature(
            (
                *INPUTS.values(),
                "joint_occurrences",
                "tied_bundles",
                "train_interval_neighbors",
                "grade_interval_neighbors",
                "draw_forest_programs",
                "predict_bundle_axis",
                "audit_ordered_amounts",
                "fit_bundle_axis",
                "direct_gather_mode",
                "train_pair_readout",
            )
        ),
    }

    def one(i):
        name = f"case_{i:03d}.json"
        ids = {k: f[name] for k, (_, f) in src.items()}
        a, b, pred, prior = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if (
            any(ids[k] != prior["input"][k] for k in SOURCES)
            or b["input"] != ids["typed_draw"]
            or any(
                pred["input"][k] != ids[k] for k in ("typed_draw", "typed_repeat_draw")
            )
        ):
            raise ValueError("Unpaired designs")
        results = {}
        stored = []
        for block in prior["groups"]:
            group = tuple(block["members"])
            if group not in aligned:
                aligned[group] = align(group, obs)
            ids_train, rows = aligned[group]
            w = (
                weights(group, ids_train, i - 1, emb["joint"])
                if len(ids_train)
                else np.empty((3, 0))
            )
            stored.append(choose(block, rows, w, domains))
        for key, v in plans(a, b).items():
            base = pred["runs"][key]["joint"]
            orig = pred["runs"][key]["original"]
            slots = addresses({**v, "operations": orig}, m)
            refs = prior["runs"][key]["groups"]
            locations = {
                h: (ix, pos)
                for ix in refs
                for pos, h in enumerate(stored[ix]["members"])
            }
            codes = {k: list(base) for k in POLICIES}
            for pos, (h, _, slot) in enumerate(slots):
                if h in locations:
                    index, j = locations[h]
                    for k in POLICIES:
                        label, value = stored[index]["choices"][k][j]
                        codes[k][pos] = emit(h, label, slot, value, opts, m)
            if (
                codes["independent"] != base
                or codes["tied"] != prior["runs"][key]["codes"]["tied"]
            ):
                raise ValueError("Independent interval replay failed")
            results[key] = {"groups": refs, "codes": codes}
        return {"input": ids, "groups": stored, "runs": results}

    batch(root / "occurrence_predictions", meta, first, one, replay)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    for k in ("first", "replay"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
