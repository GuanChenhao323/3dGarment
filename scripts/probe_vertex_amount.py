"""Condition frozen ratio readouts on identical generated action paths, with a shifted-image control."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import GATHER_MIN, decode_rule
from audit_direct_feasibility import solve
from audit_gather_conflicts import merge
from audit_gather_strips import possible, strip
from compare_visible_repairs import pair
from direct_gather_mode import family
from direct_vertex_control import signatures
from draw_port_stream import archive, checked
from grade_port_stream import score_archive
from grade_stitch_vertex import sealed
from metric_policy_factorial import restrict
from minimum_seam_radius import individual
from predict_anonymous import trajectory
from predict_pair_readout import heads
from predict_remaining_counts import BLIND, verify
from predict_stitch_program import digest, read, record_json
from score_joint_runs import effect
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_shared_lengths import groups
from summarize_visual_mates import interval, write
from train_pair_readout import addresses, backbone, encode, inputs

from sewable.gen.stitch_program import compact, expand

VIEWS = ("cells", "cells_shift", "projected", "projected_shift")
TESTS = (
    ("cells", "cells_shift"),
    ("projected", "projected_shift"),
    ("projected", "cells"),
)
METRICS = ("donor", "false_gather", "compatible", "within", "joint")


def helpers():
    return {
        **signatures(),
        **signature(
            (
                "audit_direct_feasibility",
                "audit_gather_strips",
                "direct_gather_mode",
                "audit_gather_conflicts",
                "solve_shared_lengths",
                "score_joint_runs",
                "minimum_seam_radius",
                "grade_port_stream",
                "summarize_visual_mates",
            )
        ),
    }


def replace_ratio(original, scores):
    if len(original) != len(scores):
        raise ValueError("Wrong order")
    return [
        ["gather", c[1], max(1.0 + GATHER_MIN, math.exp(float(s[8 + c[1]])))]
        if c
        else 0
        for c, s in zip(restrict(original), scores, strict=True)
    ]


@torch.no_grad()
def predict(cells, vision, blind, old, out, first):
    nets = {}
    data = {}
    for tag, paths in zip(("cells", "projected"), (cells, vision), strict=True):
        features, training, serial, plain, relations = paths
        net, x, cfg = backbone(features, training, serial, plain, "val")
        labels = heads(relations, plain, cfg)["program"]
        if len(x) != 500:
            raise ValueError("Validation only")
        nets[tag] = (net, x, labels)
        data[tag] = {
            "plain": digest(plain / "done.json"),
            "labels": digest(relations / "done.json"),
            "orders": cfg["orders"],
            "paired": cfg["paired"],
        }
    cfg, of = archive(old, "predict_stitch_vertex")
    verify(blind, BLIND)
    paths = read(blind / "prefix/paths.json")
    if (
        cfg["blind"] != digest(blind / "done.json")
        or len(paths) != 500
        or data["cells"]["orders"] != data["projected"]["orders"]
        or any(z["paired"] != cfg["paired"] for z in data.values())
        or data["cells"]["plain"] == data["projected"]["plain"]
    ):
        raise ValueError("Mismatched features")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": helpers(),
            "training": data,
            "old": digest(old / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    proof = {}
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        src = checked(old, of, i)
        path = out / name
        if not path.exists():
            tokens = paths[i - 1]["actions"]
            row = {"source": stamp, "rank": i, "input": of[name]}
            original = src["rules"]["program"]
            for label in VIEWS:
                net, x, model = nets[label.split("_")[0]]
                j = (i - 1 - int(label.endswith("_shift"))) % len(x)
                h, _, _ = encode(
                    net,
                    x[j : j + 1],
                    trajectory(tokens)[None],
                    torch.tensor([len(tokens)]),
                )
                s = model(inputs(h[0], addresses(tokens), False)).numpy()
                predicted = [decode_rule(v) for v in s]
                forced = replace_ratio(original, s)
                if label == "cells" and (
                    predicted != original or forced != restrict(original)
                ):
                    raise ValueError("Cell rule replay differs")
                expand(src["paired"]["geometry"], forced)
                row[label] = {"roles": restrict(predicted), "forced": forced}
            record_json(path, row)
        r = read(path)
        if r["rank"] != i or r["source"] != stamp or r["input"] != of[name]:
            raise ValueError("Wrong record")
        proof[name] = digest(path)
    finish(out, first, proof)


def finish(out, first, files, tables=None):
    part = "first" if first else "all"
    folder = out / part
    folder.mkdir(exist_ok=True)
    for k, v in (tables or {}).items():
        write(folder / k, v)
        files[part + "/" + k] = digest(folder / k)
    record_json(
        folder / "done.json", {"source": digest(out / "protocol.json"), "files": files}
    )
    print("complete", len(files) - len(tables or {}), flush=True)


def classify(obj, p, ops, complete, entry):
    role = {pair(*s[1:3]): s for s in expand(obj, entry["roles"])}
    extra = expand(obj, entry["forced"])
    pred = {pair(*s[1:3]): s for s in extra}
    counts = dict.fromkeys(
        (
            *METRICS,
            "gathers",
            "eligible",
            "reference_possible",
            "modal",
            "modal_within",
        ),
        0,
    )
    for target in ops:
        k = pair(*target[1:3])
        if target[0] != "gather":
            counts["false_gather"] += int(role[k][0] == "gather")
            continue
        counts["gathers"] += 1
        counts["donor"] += int(strip(role[k], target[1])[0] == "forward")
        side, band = strip(pred[k], target[1])
        if side != "forward":
            continue
        counts["eligible"] += 1
        a, b = (individual(p.edge(tuple(t)), 10.0)[1] for t in target[1:3])
        ref = strip(target, target[1])[1]
        counts["reference_possible"] += int(possible(a, b, ref))
        counts["compatible"] += int(possible(a, b, ref, band))
        # Receiver discrepancy for one common donor, evaluated at the original drawing.
        donor = p.edge(tuple(target[1])).length()
        ok = int(donor * abs(ref[0] - band[0]) <= 3.0)
        counts["within"] += ok
        if round(target[3], 5) == 1.1:
            counts["modal"] += 1
            counts["modal_within"] += ok
    if complete:
        counts["joint"] = solve(p, merge(ops, extra))[0]["feasible"]
    return counts


def summarize(rows):
    table = []
    tests = []
    for tag, g in groups(rows):
        for sub in ("all", "complete", "other"):
            h = [
                r
                for r in g
                if sub == "all"
                or (r["complete"] and (sub == "complete" or r["family"] == "other"))
            ]
            if not h:
                continue
            for v in VIEWS:
                counts = {k: sum(r[v][k] for r in h) for k in h[0][v]}
                table.append(
                    {
                        "support": tag,
                        "subset": sub,
                        "n": len(h),
                        "method": v,
                        "complete": sum(r["complete"] for r in h),
                        **counts,
                    }
                )
            if sub != "all":
                continue
            for a, b in TESTS:
                delta = np.array([[r[a][k] - r[b][k] for k in METRICS] for r in h])
                for k, z, ci in zip(METRICS, delta.T, interval(delta), strict=True):
                    tests.append(effect(tag, a, b, k, z, ci))
    return {"summary.csv": table, "contrasts.csv": tests}


def score(pred, grade, prev, controls, feasible, out, first):
    files = sealed(pred, "first" if first else "all")
    meta = read(pred / "protocol.json")
    sc, gf = score_archive(grade, "grade_direct_control")
    cfg, pf = archive(prev, "predict_reachable_vertex")
    base = read(controls / "protocol.json")
    df = sealed(controls, "all")
    check = read(feasible / "protocol.json")
    af = sealed(feasible, "all")
    if (
        len(files) != (8 if first else 500)
        or meta["code"] != digest(Path(__file__))
        or meta["helpers"] != helpers()
        or meta["old"] != cfg["vertex"]
        or base["prev"] != digest(prev / "all/done.json")
        or sc["input"] != digest(controls / "protocol.json")
        or check["grade"] != digest(grade / "all/done.json")
        or check["code"]
        != digest(Path(__file__).with_name("audit_direct_feasibility.py"))
    ):
        raise ValueError("Wrong cohort")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": helpers(),
            "input": digest(pred / "protocol.json"),
            "baseline": digest(feasible / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    proof = {}
    rows = []
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        item = checked(pred, files, i)
        old = checked(prev, pf, i)
        d = checked(controls, df, i)
        g = checked(grade, gf, i)
        f = checked(feasible, af, i)
        if (
            item["input"] != old["vertex"]
            or d["previous"] != pf[name]
            or g["input"] != df[name]
            or f["unseen"] != g["unseen"]
        ):
            raise ValueError("Unpaired")
        path = out / name
        if not path.exists():
            ops = g["proof"]["direct"]["initial"]["ops"]
            obj = d["direct"]["drawing"]["geometry"]
            p = parse_output(compact(obj), "geometry")[0]
            row = {
                "source": stamp,
                "rank": i,
                "unseen": g["unseen"],
                "input": files[name],
                "family": family(ops),
                "complete": g["direct"]["raw"]["complete"],
            }
            for tag in VIEWS:
                row[tag] = classify(obj, p, ops, row["complete"], item[tag])
            if row["complete"] and row["cells"]["joint"] != f["program"]["feasible"]:
                raise ValueError("Original feasibility changed")
            if any(
                len({row[tag][k] for tag in VIEWS}) != 1
                for k in ("eligible", "reference_possible", "gathers", "modal")
            ):
                raise ValueError("Changed eligible set")
            record_json(path, row)
        row = read(path)
        if row["rank"] != i or row["source"] != stamp or row["input"] != files[name]:
            raise ValueError("Changed row")
        rows.append(row)
        proof[name] = digest(path)
    finish(out, first, proof, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(required=True)
    for fn, names in (
        (predict, ("blind", "old", "out")),
        (score, ("pred", "grade", "prev", "controls", "feasible", "out")),
    ):
        sub = commands.add_parser(fn.__name__)
        if fn == predict:
            for k in ("cells", "vision"):
                sub.add_argument(k, type=Path, nargs=5)
        for k in names:
            sub.add_argument(k, type=Path)
        sub.add_argument("--first", action="store_true")
        sub.set_defaults(fn=fn)
    args = vars(ap.parse_args())
    if not args["out"].resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.pop("fn")(**args)
