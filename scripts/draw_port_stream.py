"""Replay generated panel plans under one frozen drawing head and three blind projections."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from predict_pair_readout import heads
from predict_port_stream import ARMS
from predict_remaining_counts import BLIND, verify
from predict_serial_plain import render
from predict_stitch_program import digest, read, record_json
from predict_stitch_vertex import decoders, generate
from seam_fragments import signature
from solve_joint_runs import solve
from solve_stitch_vertex import RULES
from train_pair_readout import backbone
from train_port_stream import helpers

from sewable.gen.stitch_program import compact

ALL = ("prefix", *ARMS)


def code():
    return signature(
        (
            "predict_port_stream",
            "predict_stitch_vertex",
            "predict_serial_plain",
            "predict_remaining_counts",
            "predict_pair_readout",
            "train_stitch_vertex",
            "predict_anonymous",
            "score_stitch_program",
            "solve_joint_runs",
            "free_pair_readout",
            "run_free_boundary",
            "free_boundary_lengths",
            "metric_policy_factorial",
            "guard_cut_geometry",
            "shared_lengths",
            "bounded_gathers",
            "solve_stitch_vertex",
        )
    )


def owners(paths):
    # Keys are local to this input. Two failed plans cannot alias a completed plan.
    cache = {}
    result = {}
    for m in ALL:
        r = paths[m]
        k = r["status"], tuple(r["actions"])
        result[m] = cache.setdefault(k, m)
    return result


def project(row, solver=solve):
    d = row["paired"]
    if d["status"] != "ok":
        return {k: {"status": "generation_rejected"} for k in RULES}
    if d["geometry"]["stitches"] != row["prefix"]["geometry"]["stitches"]:
        raise ValueError("Different stitch pairs")
    paths = solver(d["geometry"], row["rules"])
    if set(paths) != set(RULES):
        raise ValueError("Missing rule")
    return paths


def paths_of(pred, blind, paired):
    src = read(pred / "protocol.json")
    seal = read(pred / "done.json")
    if (
        src["n"] != 500
        or src["code"] != digest(Path(__file__).with_name("predict_port_stream.py"))
        or src["helpers"] != helpers()
        or src["paired"] != paired
        or seal["source"] != digest(pred / "protocol.json")
    ):
        raise ValueError("Wrong topology experiment")
    verify(blind, BLIND)
    paths = {"prefix": read(blind / "prefix/paths.json")}
    for m in ARMS:
        file = pred / (m + ".json")
        if seal["files"][m] != digest(file):
            raise ValueError("Unsealed actions")
        paths[m] = read(file)
        if [r["rank"] for r in paths[m]] != list(range(1, 501)):
            raise ValueError("Out of order")
    if len(paths["prefix"]) != 500:
        raise ValueError("Missing control")
    return paths


def archive(root, script):
    cfg = read(root / "protocol.json")
    stamp = digest(root / "protocol.json")
    seal = read(root / "all/done.json")
    if (
        cfg["code"] != digest(Path(__file__).with_name(script + ".py"))
        or cfg["helpers"] != signature(cfg["helpers"])
        or seal["source"] != stamp
        or len(seal["files"]) != 500
    ):
        raise ValueError("Stale " + script)
    return cfg, seal["files"]


def checked(root, files, i):
    name = f"case_{i:03d}.json"
    if digest(root / name) != files[name]:
        raise ValueError("Changed archive row")
    row = read(root / name)
    if row["rank"] != i or row["source"] != digest(root / "protocol.json"):
        raise ValueError("Wrong row")
    return row


@torch.no_grad()
def run(
    features, data, serial, plain, relations, blind, fit, old, solved, pred, out, first
):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    models = heads(relations, plain, cfg)
    layers, small = decoders(fit, plain, relations)
    paths = paths_of(pred, blind, cfg["paired"])
    prior, files = archive(old, "predict_stitch_vertex")
    ctrl, solutions = archive(solved, "solve_stitch_vertex")
    if (
        small
        or prior["small"]
        or len(x) != 500
        or prior["paired"] != cfg["paired"]
        or prior["fit"] != digest(fit / "done.json")
        or prior["blind"] != digest(blind / "done.json")
        or ctrl["input"] != digest(old / "protocol.json")
    ):
        raise ValueError("Mismatch with archived generator")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": code(),
            "input": digest(pred / "done.json"),
            "paired": cfg["paired"],
            "vertex": digest(old / "all/done.json"),
            "solve": digest(solved / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    sealed = {}
    counts = Counter()
    n = 8 if first else 500
    for i in range(1, n + 1):
        name = f"case_{i:03d}.json"
        seq = {m: paths[m][i - 1] for m in ALL}
        lookup = owners(seq)
        file = out / name
        if not file.exists():
            rows = {}
            ctrlrow = checked(old, files, i)
            prior_solve = checked(solved, solutions, i)
            if prior_solve["prediction"] != files[name]:
                raise ValueError("Wrong solution")
            for m in dict.fromkeys(lookup.values()):
                if m == "prefix" and i > 8:
                    continue
                image = x[i - 1 : i]
                raw = render(net, image, seq[m], i)
                z = generate(i, net, image, models, layers, seq[m], raw)
                ev = project(z)
                if m == "prefix":
                    if any(
                        compact(z[k]) != compact(ctrlrow[k])
                        for k in ("paired", "prefix", "rules")
                    ) or compact(ev) != compact(prior_solve["paths"]["paired"]):
                        raise ValueError("Prefix replay failed")
                    continue
                rows[m] = {
                    "plain": raw,
                    "drawing": z["paired"],
                    "rules": z["rules"],
                    "solutions": ev,
                }
            record_json(
                file, {"source": stamp, "rank": i, "owner": lookup, "rows": rows}
            )
        r = read(file)
        if (
            r["rank"] != i
            or r["source"] != stamp
            or r["owner"] != lookup
            or set(r["rows"]) != set(lookup.values()) - {"prefix"}
        ):
            raise ValueError("Wrong stored prediction")
        counts.update(v["drawing"]["status"] for v in r["rows"].values())
        sealed[name] = digest(file)
        if i % 25 == 0:
            print(i, dict(counts), flush=True)
    dest = out / ("first" if first else "all")
    dest.mkdir(exist_ok=True)
    record_json(dest / "done.json", {"source": stamp, "files": sealed})
    print("complete", n, dict(counts), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "blind",
        "fit",
        "old",
        "solved",
        "pred",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
