"""Decode image logits after balance training. Keep validation labels out."""

import argparse
from pathlib import Path

import torch
from boundary_bundles import Slots, backbone, load
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from decode_quadrant_plans import MIXED, evidence
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_port_balance import stamp, verify


@torch.no_grad()
def run(features, data, serial, plain, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    settings = stamp(data, plain, cfg, root)
    info = verify(root, settings, cfg, False)
    folder = root / "port_balance_fit/all"
    prev, idx = inputs(root / "plans", "all", "plan_conditional_links")
    if not (
        len(x) == 500
        and digest(root / "plans/all/done.json") == MIXED
        and settings["paired"] == prev["paired"]
        and settings["fit"] == prev["fit"]
    ):
        raise ValueError("Wrong split or baseline")
    old, keys, vocab = load(root.parent / "fit", data, plain, cfg, x)
    dec = Decoder(keys, vocab)
    net = Slots(x.size(1), vocab)
    net.load_state_dict(
        torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
    )
    if info["parameters"] != sum(p.numel() for p in old.parameters()):
        raise ValueError("Capacity")

    def predict(m):
        m.eval()
        return torch.cat([m.net(x[:112]), m.net(x[112:])]).numpy()

    z0, z1 = predict(old), predict(net)
    meta = {
        "code": digest(Path(__file__)),
        "helpers": {
            **prev["helpers"],
            **settings["helpers"],
            **signature(
                (
                    "plan_conditional_links",
                    "train_port_balance",
                    "decode_quadrant_plans",
                    "decode_boundary_bundles",
                )
            ),
        },
        "plan": settings["plan"],
        "paired": prev["paired"],
        "baseline": MIXED,
        "fit": digest(folder / "done.json"),
    }
    out = root / "port_balance_plans"
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    h = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", Path(__file__).stem)[1]
    files = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        original = checked(root / "plans", idx, i)["plans"]["joint"]
        proposed = dec.decode(z1[i - 1])["joint"]
        evidence(dec, z0[i - 1], original)
        evidence(dec, z1[i - 1], proposed)
        row = {
            "rank": i,
            "input": idx[name],
            "source": h,
            "plans": {"joint": original, "balance": proposed},
            "logits": z1[i - 1].tolist(),
        }
        if pilot and i in PILOT and row != checked(out, pilot, i):
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        files[name] = digest(out / name)
        if i % 50 == 0:
            print("decoded", i, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
