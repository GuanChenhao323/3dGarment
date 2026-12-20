"""Cross the archived assignment-aware head with operation-conditioned neighborhood shrinkage."""

import argparse
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from draw_forest_programs import backbone, batch, control, drawing, heads, receivers
from draw_occupancy import ARMS, PLANS
from draw_port_stream import checked
from execute_local_shape_prior import BLIND, policies
from fit_stitch_address_table import config
from local_shape_prior import catalog, make, train
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from seam_fragments import signature
from train_orbit_margin import reload_heads

from sewable.gen.stitch_program import compact

PLAN = Path("docs/assignment-prior.md")
FIT = "1fed4a21bd4c1d5fca38d5f299c1aef082536c056d7461a25c69bc623c720d08"
FILES = (
    *BLIND,
    ("occupancy_tree", "plan_occupancy_tree", PLANS),
    (
        "occupancy_draw",
        "draw_occupancy",
        "e374279b9d4c45412687b2e196d616d42d39003272ff957eb3a607ec9acf0bc6",
    ),
)
LEVELS = ("free", "adaptive", "role", "combined")


def smooth(d, rules, tables, pilot):
    packet = {
        "entries": [{"draft": 0, "rules": rules}],
        "runs": {"1212": {"original": 0}},
        "drawings": [d],
    }
    return make(packet, tables, pilot)["drawings"]["role"]


def programs(plans, runs):
    if set(plans) != set(ARMS) or set(runs) != set(ARMS) or runs["base"] != 0:
        raise ValueError("Wrong programs")
    group = {}
    keys = {}
    for k in ARMS:
        v = plans[k]
        key = compact([v["actions"], v["operations"], v["mode"]])
        if keys.setdefault(key, len(keys)) != runs[k]:
            raise ValueError("Inconsistent deduplication")
        group.setdefault(runs[k], v)
    return list(group.values())


def build(ctx, alt, i, inputs, tables):
    old, prior, plan, archive = inputs
    u, rules = policies(old)
    draws = [{"drawing": old["drawings"][u], "rules": rules}, *archive["new"]]
    rows = []
    runs = archive["runs"]
    for j, (v, item) in enumerate(
        zip(programs(plan["plans"], runs), draws, strict=True)
    ):
        free = item["drawing"]
        ops = item["rules"]["original"]
        if (
            v["operations"] != ops
            or v["mode"] != item["rules"]["mode"]
            or free != drawing(ctx, i, v)
        ):
            raise ValueError("Free replay")
        role = smooth(free, ops, tables, i in PILOT)
        if j == 0 and role != prior["drawings"]["role"]:
            raise ValueError("Local replay")
        adaptive = drawing(alt, i, v)
        combined = smooth(adaptive, ops, tables, i in PILOT)
        rows.append(
            {
                "rules": item["rules"],
                "drawings": {
                    "free": free,
                    "adaptive": adaptive,
                    "role": role,
                    "combined": combined,
                },
            }
        )
    return {"runs": runs, "programs": rows}


@torch.no_grad()
def run(
    features, data, serial, plain, relations, fit, prior, paired, root, first, replay
):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(fit, cfg, plain, relations, False)
    vec, small = control(prior, cfg, plain, relations, fit)
    ctx = net, x, heads(relations, plain, cfg), recv["independent"], vec
    adaptive = reload_heads(root, "full", cfg, prior)["adaptive"]
    alt = (*ctx[:-1], {**vec, "free": adaptive})
    archives = [inputs(root / n, "all", s) for n, s, _ in FILES]
    m = archives[0][0]
    if not (
        not short
        and not small
        and digest(root / "orbit_fit/full/done.json") == FIT
        and m["weights"]
        == [digest(p / "done.json") for p in (plain, relations, fit, prior)]
        and m["paired"] == cfg["paired"] == config(paired)["paired"]
        and all(digest(root / n / "all/done.json") == h for n, _, h in FILES)
    ):
        raise ValueError("Source")
    tables = catalog(train(paired))
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "draw_forest_programs",
                    "draw_occupancy",
                    "execute_local_shape_prior",
                    "grade_local_shape_prior",
                    "local_shape_prior",
                    "train_orbit_margin",
                    "train_curve_assignment",
                    "panel_role_projection",
                    "draw_port_stream",
                    "compare_vertex_transfer",
                    "fit_stitch_address_table",
                    "predict_pair_readout",
                )
            ),
        },
        "plan": digest(PLAN),
        "paired": cfg["paired"],
        "sources": [h for _, _, h in FILES],
        "fit": FIT,
    }

    def one(i):
        rows = [
            checked(root / n, f, i)
            for (n, _, _), (_, f) in zip(FILES, archives, strict=True)
        ]
        hashes = [f[f"case_{i:03d}.json"] for _, f in archives]
        if rows[1]["input"] != hashes[0] or rows[3]["input"] != [hashes[2], hashes[0]]:
            raise ValueError("Mixed plans")
        return {"input": hashes, **build(ctx, alt, i, rows, tables)}

    batch(root / "assignment_prior", stamp, first, one, replay)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior",
        "paired",
        "root",
    ):
        p.add_argument(k, type=Path)
    for k in ("first", "replay"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
