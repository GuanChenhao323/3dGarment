"""Intervene only on the source of role supervision at a common gather ratio."""

import argparse
from pathlib import Path

import torch
from anonymous_pattern import decode_rule
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from predict_anonymous import trajectory
from predict_inverse_gather import prior
from predict_pair_readout import heads
from predict_part_aux import helpers
from predict_receiver import solve
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from solve_modal_gather import fixed
from train_pair_readout import addresses, backbone, encode
from train_pair_readout import inputs as endpoints

SLOTS = {"sum": "plain", "mean": "both"}


def change(old, new):
    if len(old) != len(new):
        raise ValueError("Unpaired labels")
    return {
        "changed": sum(a != b for a, b in zip(old, new, strict=True)),
        "removed": sum(bool(a) and not b for a, b in zip(old, new, strict=True)),
        "added": sum(not a and bool(b) for a, b in zip(old, new, strict=True)),
        "reversed": sum(
            bool(a) and bool(b) and a[1] != b[1] for a, b in zip(old, new, strict=True)
        ),
    }


def source(draw, base, key):
    if key == "prefix":
        return base["independent"]["drawing"], base["rules"].get("program_fixed", [])
    e = draw["entries"][key]
    return e["drawing"], e["rules"].get("program_fixed", [])


@torch.no_grad()
def roles(net, x, heads_, tokens):
    h, _, _ = encode(net, x, trajectory(tokens)[None], torch.tensor([len(tokens)]))
    z = endpoints(h[0], addresses(tokens), False)
    return {
        m: fixed([decode_rule(s) for s in heads_[m](z).numpy()], 1.1)
        for m in ("measured", "program")
    }


def run(
    features, data, serial, plain, relations, pred, draw, base, out, first, project
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    part = "first" if first else "all"
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    dm, df = inputs(draw, "all", "verify_part_aux")
    _, bf = prior(base)
    pf = sealed(pred, "all")
    pm = read(pred / "protocol.json")
    net, x, cfg = backbone(features, data, serial, plain, "val")
    heads_ = heads(relations, plain, cfg)
    if (
        dm["base"] != digest(base / "all/done.json")
        or dm["pred"] != digest(pred / "protocol.json")
        or pm["helpers"] != helpers()
        or dm["paired"] != cfg["paired"]
        or pm["small"]
    ):
        raise ValueError("Stale generation")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "predict_anonymous",
                    "predict_pair_readout",
                    "predict_inverse_gather",
                    "predict_receiver",
                    "solve_modal_gather",
                    "train_pair_readout",
                    "anonymous_pattern",
                    "compare_vertex_transfer",
                    "direct_gather_mode",
                    "draw_port_stream",
                    "verify_part_aux",
                )
            ),
            "draw": digest(draw / "all/done.json"),
            "pred": digest(pred / "all/done.json"),
            "fit": digest(relations / "done.json"),
            "base": dm["base"],
        },
    )
    stamp = digest(out / "protocol.json")
    if project:
        cache = read(out / (part + "_labels") / "done.json")
        if cache["source"] != stamp:
            raise ValueError("Changed labels")
        folder = out / "solved"
        folder.mkdir(exist_ok=True)
        record_json(
            folder / "protocol.json",
            {
                "code": digest(Path(__file__)),
                "helpers": read(out / "protocol.json")["helpers"],
                "input": stamp,
            },
        )
        record_json(
            folder / f"input_{part}.json",
            {"input": digest(out / (part + "_labels") / "done.json")},
        )
    files = {}
    totals = {
        m: dict.fromkeys(("changed", "removed", "added", "reversed", "designs"), 0)
        for m in SLOTS.values()
    }
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        d, b, p = [
            checked(root, h, i) for root, h in ((draw, df), (base, bf), (pred, pf))
        ]
        if d["pred"] != pf[f] or d["old"] != bf[f]:
            raise ValueError("Wrong drawing")
        row = {"source": stamp, "rank": i, "input": df[f], "interventions": {}}
        if project:
            labels = checked(out, cache["files"], i)
            row = {
                "source": digest(folder / "protocol.json"),
                "rank": i,
                "input": cache["files"][f],
                "solutions": {},
            }
            if labels["input"] != df[f]:
                raise ValueError("Lost pairing")
        for slot, m in SLOTS.items():
            key = d["use"][slot]
            if key in row.get("solutions", row.get("interventions", {})):
                continue
            drawing, prior_codes = source(d, b, key)
            if drawing["status"] != "ok":
                continue
            if project:
                new = labels["interventions"][key]["new"]
                if new != prior_codes:
                    row["solutions"][key] = solve(drawing, {"measured": new})[
                        "measured"
                    ]
            else:
                block = p[m]
                idx = block["picks"]["mean"]
                if idx is None:
                    raise ValueError("Missing path")
                result = roles(net, x[i - 1 : i], heads_, block["beam"][idx]["actions"])
                if result["program"] != prior_codes:
                    raise ValueError("Failed role replay")
                new = result["measured"]
                row["interventions"][key] = {"new": new, **change(prior_codes, new)}
        if not project:
            for slot, m in SLOTS.items():
                entry = row["interventions"].get(d["use"][slot])
                if entry:
                    for k in ("changed", "removed", "added", "reversed"):
                        totals[m][k] += entry[k]
                    totals[m]["designs"] += int(entry["changed"] > 0)
        dst = (folder if project else out) / f
        record_json(dst, row)
        files[f] = digest(dst)
    if project:
        finish(folder, part, files)
    else:
        for m, v in totals.items():
            print(m, v, flush=True)
        finish(out, part + "_labels", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "pred",
        "draw",
        "base",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--project", action="store_true")
    run(**vars(ap.parse_args()))
