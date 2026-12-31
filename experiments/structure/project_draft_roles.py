"""Project frozen role changes on precisely the same raw drawings as Height."""

import argparse
from pathlib import Path

import torch
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import predict_draft_roles as pred

archive = pred.archive
store = pred.store
STUDY = "draft_role_projection"
SPEC = Path("docs/draft-role-projection.md")
ARCHIVES = {
    **archive.INPUTS,
    pred.STUDY: "06282ec95bef931a8baa18896867cc4443b24201cbb8930502b73f5e3be10a77",
}
ARMS = ("fused_graph", "fused_pair", "fused_proxy")


def generate(i, items, sig):
    h, r, trial = items
    plan, d = archive.source([h, r], sig)
    if trial["input"] != {k: sig[k] for k in archive.INPUTS}:
        raise ValueError("Misaligned predictions")
    if d is None or d["drawing"]["status"] != "ok":
        if "failure" not in trial:
            raise ValueError("Lost draft")
        return {"rejection": "generation"}
    if trial["commands"]["height"] != plan["operations"]:
        raise ValueError("Wrong baseline")
    rules = {k: trial["commands"][k] for k in ARMS}
    return archive.exe.legacy.transfer(d["drawing"], d, rules)


def run(root, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = read(root / pred.STUDY / "protocol.json")
    if cfg["code"] != digest(Path(pred.__file__)) or cfg["archives"] != archive.INPUTS:
        raise ValueError("Different proposals")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "paired": cfg["paired"],
        "modules": [digest(Path(v.__file__)) for v in (archive, pred, store)],
        "helpers": signature(
            (
                "transfer_typed_links",
                "project_neutral_joint",
                "solve_local_seam_graph",
                "predict_receiver",
            )
        ),
    }
    store.stage(root, STUDY, tag, full, published, generate)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
