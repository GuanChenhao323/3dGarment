"""Draw and project S314 Joint plans before joining any validation grades."""

import argparse
from pathlib import Path

import torch
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import execute_command_counts as height
from sewable.gen.stitch_program import compact, expand

store = height.store
prior = height.drawing
STUDY = "boundary_geometry"
SPEC = Path("docs/boundary-to-geometry.md")
ARCHIVES = {
    "boundary_energy_plans": "5d878c101f8c7cab746a31102ed467d59144d8a4bcd55612f57e21e3586ad776",
    "command_count_plans": "53c7b1e78a95e6a2d1d1d558e68aa31a9a12d119edfba2aab4691a00bbd9332e",
    height.STUDY: "a4fd6ca86609126058dcb71f982abc118c5d6cd534952a342fcec2f57d0bb88d",
    **height.INPUTS,
}
POLICIES = ("equal", "mode", "predicted", "aligned", "shift", "layout")


def prepare(items, sig):
    planner, counts, extra, base, raw = items
    if (
        planner["input"]["height_draw"] != sig["height_draw"]
        or counts["input"]["boundary_energy_plans"] != sig["boundary_energy_plans"]
        or any(extra["input"][k] != sig[k] for k in height.INPUTS)
    ):
        raise ValueError("Plan pairing drift")
    old, entry = height.source([base, raw], sig)
    plan = planner["plans"]["joint"]
    t = plan.get("actions")
    if not t or set(counts["outputs"]) != {"aligned", "layout", "shift"}:
        raise ValueError("Missing sealed prediction")
    same = t == old.get("actions")
    if same and plan["stitches"] != old["stitches"]:
        raise ValueError("Actions and stitches disagree")
    rules = {
        "equal": [0] * len(plan["stitches"]),
        "mode": plan["mode"],
        "predicted": plan["operations"],
        **counts["outputs"],
    }
    if any(len(v) != len(plan["stitches"]) for v in rules.values()):
        raise ValueError("Incomplete operation vector")
    return plan, same, entry, rules


def generate(ctx, i, items, sig):
    plan, same, entry, rules = prepare(items, sig)
    t = plan["actions"]
    d = entry["drawing"] if same else prior.free(ctx, i, t)
    if same and i <= 8 and compact(d) != compact(prior.free(ctx, i, t)):
        raise ValueError("Reproduction failed")
    cache = {"rules": {}, "solutions": {}}
    if d["status"] == "ok":
        if d["geometry"]["stitches"] != plan["stitches"]:
            raise ValueError("Changed addresses")
        for codes in rules.values():
            expand(d["geometry"], codes)
        if same:
            cache = {k: {**entry[k], **items[2][k]} for k in cache}
    return {
        "same": int(same),
        "drawing": d,
        "fallback": items[1]["fallback"],
        **height.exe.legacy.transfer(d, cache, rules),
    }


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    prior_dir,
    trained,
    root,
    paired,
    full,
    published,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    weights = [
        digest(p / "done.json") for p in (plain, relations, fit, prior_dir, trained)
    ]
    key = digest(paired / "paired.json")
    if weights != read(root / prior.STUDY / "protocol.json")["weights"] or any(
        read(root / k / "protocol.json")["paired"] != key
        for k in (
            "height_draw",
            "command_count_plans",
            "boundary_energy_plans",
            height.STUDY,
        )
    ):
        raise ValueError("Backbone or pairing drift")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": key,
        "weights": weights,
        "archives": ARCHIVES,
        "modules": [
            digest(Path(m.__file__))
            for m in (height, prior, prior.model, store, height.exe.legacy)
        ],
        "helpers": signature(
            (
                "draw_conditional_links",
                "draw_panel_vectors",
                "train_panel_vectors",
                "predict_receiver",
                "project_neutral_joint",
                "solve_local_seam_graph",
                "transfer_typed_links",
            )
        ),
    }
    ctx = prior.model.context(
        features, data, serial, plain, relations, fit, prior_dir, trained, paired
    )
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: generate(ctx, i, items, sig),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior_dir",
        "trained",
        "root",
        "paired",
    ):
        p.add_argument(name, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
