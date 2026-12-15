"""Generate three anonymous drawings and exchange instructions before evaluation."""

import argparse
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import SCALE, decode_rule, draw
from audit_boundary_bundles import restore
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_receiver import solve
from predict_stitch_program import digest, read, record_json
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from train_edge_messages import ARMS, graph, load, pack, slots
from train_pair_readout import addresses, backbone

from sewable.gen.stitch_program import compact, expand

POLICIES = ("equal", "anonymous", "measured", "program")


def generate(i, x, nets, seq, names, lookup, anon):
    e, l = graph(seq, names, lookup)
    if not torch.equal(torch.column_stack((e[l[:, :2], 7], l[:, 2])), addresses(seq)):
        raise ValueError("Incorrect donor order")
    batch = pack([(e, l)])
    result = {}
    policies = {"equal": [0] * len(l), "anonymous": anon}
    for arm in ARMS:
        shape, scores = nets[arm](x, batch, arm == "plain")
        if not torch.isfinite(shape).all() or not torch.isfinite(scores).all():
            raise ValueError("Nonfinite weights or outputs")
        if arm != "plain":
            policies[arm] = [decode_rule(z) for z in scores.tolist()]
        values = np.zeros((len(seq), len(SCALE)))
        kinds = np.full(len(seq), -1)
        values[e[:, 7].numpy()] = np.sinh(shape[:, 4:].double().numpy()) * SCALE
        kinds[e[:, 7].numpy()] = shape[:, :4].argmax(1).numpy()
        obj, order = draw(seq, kinds, values)
        if order != l[:, 2].tolist():
            raise ValueError("Permuted codes")
        d = {"rank": i, "geometry": obj, "status": "ok"}
        try:
            parse_output(compact(obj), "geometry")
        except ERRORS as exc:
            d.update(status="generation_rejected", reason=str(exc))
        result[arm] = d
    if set(policies) != set(POLICIES) or any(
        len(c) != len(l) for c in policies.values()
    ):
        raise ValueError("Missing rules")
    if len({compact(d["geometry"]["stitches"]) for d in result.values()}) != 1:
        raise ValueError("Changed pairing")
    return result, policies


@torch.no_grad()
def run(features, data, serial, plain, root, out, first, smoke):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    fit = root / "fit"
    trained = root / "messages"
    nets = load(trained, fit, cfg, data, plain, x, smoke)
    lookup = slots(fit)
    bm, bf = inputs(root / "blind", "all", "decode_boundary_bundles")
    rm, rf = inputs(root / "roles", "all", "read_bundle_roles")
    net = read(fit / "all/done.json")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and bm["fit"] == digest(fit / "all/done.json")
        and rm["decoded"] == digest(root / "blind/all/done.json")
        and rm["paired"] == bm["paired"] == cfg["paired"]
        and len(x) == 500
        and (first or not smoke)
    ):
        raise ValueError("Mixed inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "anonymous_pattern",
                    "audit_boundary_bundles",
                    "train_edge_messages",
                    "train_pair_readout",
                    "draw_port_stream",
                    "predict_receiver",
                    "score_stitch_program",
                    "free_pair_readout",
                    "solve_local_seam_graph",
                )
            ),
            "blind": rm["decoded"],
            "roles": digest(root / "roles/all/done.json"),
            "trained": digest(trained / ("first" if smoke else "all") / "done.json"),
            "paired": cfg["paired"],
            "smoke": smoke,
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "draw_edge_messages")[1]
    files = {}
    totals = {a: {"method": a, "n": 0, "valid": 0, "requests": 0} for a in ARMS}
    for i in range(113, 121 if first else 501):
        k = f"case_{i:03d}.json"
        d = checked(root / "blind", bf, i)
        r = checked(root / "roles", rf, i)
        if pilot and i <= 120:
            row = checked(out, pilot, i)
            if row["blind"] != bf[k] or row["roles"] != rf[k]:
                raise ValueError("Pilot drift")
        else:
            path = d["plans"]["joint"]
            masks, _ = restore(net, path, False)
            names = sorted(k[0] for k in masks)
            drawings, codes = generate(
                i,
                x[i - 1 : i],
                nets,
                path["actions"],
                names,
                lookup,
                r["codes"]["anonymous"],
            )
            solutions = {}
            for a, drawing in drawings.items():
                if drawing["status"] == "ok":
                    for c in codes.values():
                        expand(drawing["geometry"], c)
                    solutions[a] = solve(drawing, codes)
                    if set(solutions[a]) != set(POLICIES):
                        raise ValueError("Missing projection")
            row = {
                "rank": i,
                "source": stamp,
                "blind": bf[k],
                "roles": rf[k],
                "drawings": drawings,
                "codes": codes,
                "solutions": solutions,
            }
            record_json(out / k, row)
        for a in ARMS:
            totals[a]["n"] += 1
            totals[a]["valid"] += int(row["drawings"][a]["status"] == "ok")
            totals[a]["requests"] += len(row["codes"]["equal"])
        files[k] = digest(out / k)
        if i % 20 == 0:
            print(i, flush=True)
    finish(
        out, "first" if first else "all", files, {"counts.csv": list(totals.values())}
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    run(**vars(ap.parse_args()))
