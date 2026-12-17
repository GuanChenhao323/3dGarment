"""Plan with rival-trained tails, replaying the direct head before grading."""

import argparse
import json
from pathlib import Path

import torch
from boundary_bundles import load
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from profile_energy import features as matrix
from profile_energy import optimize, tails
from propose_bundle_graphs import FIT, Search
from seam_fragments import signature
from train_pair_readout import backbone
from train_rivals import METHODS, restore

from sewable.gen.stitch_program import compact


@torch.no_grad()
def run(features, data, serial, plain, fit, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    m, f = inputs(root / "plans", "all", "plan_conditional_links")
    if (
        len(x) != 500
        or m["fit"] != FIT
        or digest(fit / "all/done.json") != FIT
        or m["paired"] != cfg["paired"]
    ):
        raise ValueError("Unexpected cohort")
    net, keys, vocab = load(fit, data, plain, cfg, x)
    search = Search(keys, vocab)
    models, widths = restore(root, data, plain, cfg, x)
    scores = torch.cat([net.net(x[:112]), net.net(x[112:])]).numpy()
    pred = {k: models[k](x).double().sigmoid().numpy() for k in models}
    mat = matrix(search, len(widths))
    prev, ff = inputs(root / "profile_draw", "all", "plan_profile")
    if prev["plans"] != digest(root / "plans/all/done.json") or prev[
        "weights"
    ] != digest(root / "profile_fit/all/done.json"):
        raise ValueError("Different comparison")
    out = root / "rival_draw"
    stamp = {
        "code": digest(Path(__file__)),
        "parent": digest(root / "profile_draw/all/done.json"),
        "plan": digest(Path("docs/profile-rivals.md")),
        "plans": digest(root / "plans/all/done.json"),
        "weights": digest(root / "rival_fit/all/done.json"),
        "fit": FIT,
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "plan_profile",
                    "train_rivals",
                    "profile_energy",
                    "train_profile",
                    "marginal_draw",
                    "boundary_bundles",
                    "plan_conditional_links",
                    "propose_bundle_graphs",
                )
            ),
        },
    }
    old = None if first else inputs(out, "first", Path(__file__).stem)[1]
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    saved = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        b = checked(root / "plans", f, i)["plans"]["joint"]
        costs = search.costs(scores[i - 1])
        plans = {}
        prior = checked(root / "profile_draw", ff, i)
        if prior["input"] != f[name]:
            raise ValueError("Wrong row")
        for k in ("profile", *METHODS):
            ps = tails(pred[k][i - 1], widths)
            solution = optimize(search, costs, b, mat, ps)
            if k == "profile" and solution != prior["plans"][k]:
                raise ValueError("Profile plan mismatch")
            plans[k] = {**solution, "tails": [v.tolist() for v in ps]}
        row = json.loads(
            compact(
                {
                    "rank": i,
                    "source": digest(out / "protocol.json"),
                    "input": [f[name], ff[name]],
                    "plans": plans,
                }
            )
        )
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        if i % 25 == 0:
            print("sealed", i, flush=True)
    finish(out, "first" if first else "all", saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "fit", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
