"""Execute the frozen garment count head on previously generated Height drawings."""

import argparse
from pathlib import Path

import torch
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import draw_height_programs as drawing
from experiments.structure import predict_command_counts as pred

exe = drawing.exe
store = pred.store
gen = pred.gen
STUDY = "count_transfer"
SPEC = Path("docs/count-transfer.md")
FIT = "e08bf38588993183fe81a04946eb7e2ba48c33ba85be2339a2ff8ef7a9c1f4ea"
INPUTS = {
    "height_draw": drawing.ARCHIVES["height_draw"],
    drawing.STUDY: "b78431e620a1f460d239ab21b70d7a18a8ac986b700f94e964c993071b839fd9",
}
ARMS = ("aligned", "type")


def source(items, sig):
    base, raw = items
    if raw["input"]["height_draw"] != sig["height_draw"]:
        raise ValueError("Wrong drawing")
    plan = base["plans"]["height"]
    owner = raw["owners"]["height"]
    if owner is None:
        if "failure" not in plan:
            raise ValueError("Missing generation")
        return plan, None
    entry = raw["entries"][owner]
    d = entry["drawing"]
    if d["status"] == "ok" and (
        entry["rules"]["height_predicted"] != plan["operations"]
        or entry["rules"]["height_mode"] != plan["mode"]
        or d["geometry"]["stitches"] != plan["stitches"]
    ):
        raise ValueError("Original program changed")
    return plan, entry


@torch.no_grad()
def run(features, data, serial, plain, root, tower, cells, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    inputs = root, features, data, serial, plain, tower, cells
    m, nets, x, record, paired = pred.restore(*inputs, FIT)
    b, scores, key = exe.spatial.load_bank(*inputs, exe.FIT)
    if (
        b != m
        or key != paired
        or read(root / drawing.STUDY / "protocol.json")["paired"] != paired
    ):
        raise ValueError("Incompatible layout or image source")
    reader = gen.Reader(m)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "fit": FIT,
        "height": exe.FIT,
        "archives": INPUTS,
        "paired": paired,
        "modules": [
            digest(Path(q.__file__))
            for q in (drawing, exe, exe.spatial, exe.legacy, store, gen, pred, pred.fit)
        ],
        "helpers": signature(
            (
                "plan_typed_links",
                "project_neutral_joint",
                "solve_local_seam_graph",
                "predict_receiver",
            )
        ),
    }

    def generate(i, items, sig):
        plan, entry = source(items, sig)
        if entry is None:
            return {"rejection": "missing_plan"}
        d = entry["drawing"]
        if d["status"] != "ok":
            return {"rejection": d["status"]}
        z = scores["height"][0][i - 1]
        menus = reader.options(plan, reader.extract(plan, z))
        local, _, states = gen.paths(menus)
        picks = reader.dec.offsets[:-1] + plan["picks"]
        layout = pred.fit.encode(torch.from_numpy(picks[None]), record["direct"])
        logits = nets["aligned"](x[[i - 1]], layout)
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite score")
        count = pred.choose(states, record["classes"], logits[0].tolist())
        path = states[count][2] if count is not None else local
        choices = {
            "aligned": reader.expand(plan, menus, path),
            "type": reader.expand(plan, menus, local),
        }
        return {
            "fallback": int(count is None),
            **exe.legacy.transfer(d, entry, choices),
        }

    store.stage(root, STUDY, tag, full, published, generate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in exe.spatial.fit.ARGS:
        if k != "paired":
            parser.add_argument(k, type=Path)
    for k in ("full", "published"):
        parser.add_argument("--" + k, action="store_true")
    run(**vars(parser.parse_args()))
