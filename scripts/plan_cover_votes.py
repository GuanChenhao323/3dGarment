"""Choose a feasible plan using one frozen image network, before reference access."""

import argparse
from pathlib import Path

import numpy as np
import torch
from audit_bundle_counts import DRAW, vocabulary
from boundary_bundles import compile_actions
from bundle_covers import BRANCHES, FIT, SPEC, search
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from draw_forest_programs import batch
from draw_port_stream import checked
from plan_conditional_links import private
from plan_typed_links import attach
from predict_stitch_program import digest, read
from seam_fragments import signature
from train_panel_rebalance import ORIGINAL
from train_typed_links import Slots, backbone, pool

from sewable.gen.stitch_program import compact


def materialize(dec, ids, bank, raw):
    d = {k: v[t] for k, v, t in zip(dec.keys, dec.vocab, ids, strict=True) if t}
    return attach(dec, {"actions": compile_actions(d), "picks": list(ids)}, bank, raw)


@torch.no_grad()
def run(features, data, serial, plain, root, first, replay):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    src = root / "panel_rebalance_draw"
    meta, files = inputs(src, "all", "plan_panel_rebalance")
    model_path = root / "panel_rebalance_fit/all"
    fit = read(model_path / "done.json")
    f = model_path / "typed.pt"
    spec = root / "typed_fit/all/done.json"
    if not (
        len(x) == 500
        and digest(spec) == ORIGINAL
        and digest(src / "all/done.json") == DRAW
        and digest(model_path / "done.json") == meta["fit"] == FIT
        and cfg["paired"] == meta["paired"]
        and fit["fits"]["typed"]["hash"] == digest(f)
    ):
        raise ValueError("Changed upstream")
    m = read(spec)
    dec = Decoder(*vocabulary(m))
    model = Slots(x.size(1), [range(j) for j in m["width"]])
    model.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
    model.eval()
    raw = torch.cat([model.net(x[:112]), model.net(x[112:])])
    parent = torch.tensor(m["parent"])
    if not np.array_equal(dec.groups[parent.numpy()], model.group.numpy()):
        raise ValueError("Different groups")
    merged = pool(raw, parent, len(m["bank"])).numpy()
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "bundle_covers",
                    "audit_bundle_counts",
                    "plan_panel_rebalance",
                    "boundary_bundles",
                    "decode_boundary_bundles",
                )
            ),
        },
        "sources": [DRAW, ORIGINAL, FIT],
        "paired": cfg["paired"],
        "plan": digest(SPEC),
    }

    def one(i):
        item = checked(src, files, i)
        orig = item["plans"]["typed"]
        if "actions" not in orig:
            raise ValueError("Different frozen controls")
        z = merged[i - 1].astype(float)

        def build(ids):
            return materialize(dec, ids, m["bank"], raw[i - 1].numpy())

        check = build(orig["picks"])
        if any(compact(v) != compact(orig[k]) for k, v in check.items()):
            raise ValueError("Incumbent replay drift")
        tables = {}
        plans = {"original": orig}
        for branch in BRANCHES:
            selected, tables[branch] = search(dec, z, orig, branch)
            for key, ids in selected.items():
                p = build(ids)
                if p["slots"] != orig["slots"]:
                    raise ValueError("Changed panels")
                plans[key] = p
        return {"input": files[f"case_{i:03d}.json"], "plans": plans, "search": tables}

    batch(root / "cover_votes", stamp, first, one, replay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--first", action="store_true")
    parser.add_argument("--replay", action="store_true")
    run(**vars(parser.parse_args()))
