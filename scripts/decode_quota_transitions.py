"""Compose local count triples without seeing validation targets or support strata."""

import argparse
from pathlib import Path

import torch
from balance_panel_quotas import balance, status
from compare_vertex_transfer import inputs
from decode_planned_stitches import predict
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_joint_assignment import infer
from predict_joint_assignment import load as assignment
from predict_stitch_program import digest, record_json
from quota_transitions import Inventory, train_plans
from seam_fragments import signature
from train_panel_counts import extract
from train_parallel_quotas import load
from train_planned_stitches import ARMS
from train_planned_stitches import load as decoders

STAGES = ("serial", "balanced", "local", "interface")


def batch(x, ids, rows, model, inv, nets, match):
    z = model.image(x[[i - 1 for i in ids]])
    counts = (model.count(z).argmax(1) + 1).tolist()
    proposals = []
    images = []
    plans = []
    for i, old, h, n in zip(ids, rows, z, counts, strict=True):
        scores = model.fields(h[None], n)[0].log_softmax(-1).numpy()
        base, score = balance(scores)
        if base != old["plans"]["balanced"]["plan"]:
            raise ValueError("Changed field prediction")
        row = {k: old["plans"][k] for k in STAGES[:2]}
        known = {tuple(map(tuple, v["plan"])): v for v in row.values()}
        for k in STAGES[2:]:
            plan, value = inv.best(scores, k == "interface")
            if value is not None and value > score + 1e-5:
                raise ValueError("Exceeds relaxed optimum")
            score = float("-inf") if value is None else value
            key = tuple(map(tuple, plan))
            if key not in known:
                v = {"plan": plan, "status": status(plan)}
                known[key] = v
                if v["status"] == "ok":
                    v["idx"] = len(images)
                    images.append(i - 1)
                    plans.append(plan)
            row[k] = known[key]
        proposals.append(row)
    if images:
        features = x[images]
        for a in ARMS:
            actions = [r["actions"] for r in predict(nets[a], features, plans, False)]
            joint = infer(match, features, actions)
            for row in proposals:
                for v in row.values():
                    if "idx" in v:
                        j = v["idx"]
                        seq = {"original": actions[j], "joint": joint[j]["joint"]}
                        if not all(
                            extract(u) == list(map(tuple, v["plan"]))
                            for u in seq.values()
                        ):
                            raise ValueError("Changed quotas")
                        v[a] = seq
        for row in proposals:
            for v in row.values():
                v.pop("idx", None)
    return proposals


@torch.no_grad()
def run(features, data, serial, plain, fit, prior, matching, decoded, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    match, x, cfg = assignment(features, data, serial, plain, matching, False)
    model = load(fit, data, plain, cfg, x, False)
    nets = decoders(prior, plain, data, cfg, x, False)
    dm, df = inputs(decoded, "all", "decode_parallel_quotas")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and not dm["small"]
        and dm["paired"] == cfg["paired"]
        and dm["weights"] == digest(fit / "all/done.json")
        and dm["matching"] == digest(matching / "done.json")
        and len(x) == 500
    ):
        raise ValueError("Blind study mismatch")
    plans = train_plans(data, cfg["paired"])
    inv = Inventory(plans)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "quota_transitions",
                    "balance_panel_quotas",
                    "train_panel_counts",
                    "train_parallel_quotas",
                    "train_planned_stitches",
                    "decode_planned_stitches",
                    "predict_joint_assignment",
                    "train_joint_assignment",
                    "train_pair_readout",
                    "draw_port_stream",
                    "anonymous_pattern",
                )
            ),
            "paired": cfg["paired"],
            "training": digest(data / "protocol.json"),
            "weights": digest(prior / "all/done.json"),
            "parent": digest(decoded / "all/done.json"),
            "sizes": [len(plans), len(inv.triples), len(inv.observed)],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "decode_quota_transitions")[1]
    files = {}
    for start in range(113, 121 if first else 501, 8):
        ids = list(range(start, min(start + 8, 501)))
        old = [checked(decoded, df, i) for i in ids]
        for i, item in zip(
            ids, batch(x, ids, old, model, inv, nets, match), strict=True
        ):
            name = f"case_{i:03d}.json"
            r = {"rank": i, "source": stamp, "input": df[name], "plans": item}
            if pilot and i <= 120 and checked(out, pilot, i) != r:
                raise ValueError("Changed pilot")
            record_json(out / name, r)
            files[name] = digest(out / name)
        if start % 64 == 49:
            print(start, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "fit",
        "prior",
        "matching",
        "decoded",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
