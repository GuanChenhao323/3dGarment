"""Compare autonomous coordinates and solver outcomes with and without part supervision."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from draw_prefix_beam import RULES, render_choice, solve_choices, sources
from grade_prefix_beam import grade_one, summarize
from grade_stitch_vertex import sealed
from predict_inverse_gather import prior
from predict_pair_readout import heads
from predict_part_aux import helpers
from predict_receiver import load
from predict_remaining_counts import BLIND, verify
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from seam_fragments import signature
from train_pair_readout import backbone

# Reuse the three physical slots of grade_prefix_beam, then rename both sides of every contrast.
SLOTS = {"prefix": "original", "sum": "plain", "mean": "both"}


def selected(row, original):
    p = {"original": original["actions"] if original["status"] == "ok" else None}
    for k in ("plain", "both"):
        block = row[k]
        j = block["picks"]["mean"]
        p[k] = block["beam"][j]["actions"] if j is not None else None
    return p


def batch_solve(tasks, workers):
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (name, h) in enumerate(pool.map(solve_choices, tasks), 1):
            results[name] = h
            if i % 50 == 0:
                print(i, flush=True)
    return results


def owners(v):
    use = {}
    drafts = {}
    for slot, arm in SLOTS.items():
        key = next((k for k in drafts if drafts[k] == v[arm]), slot)
        use[slot] = key
        if key == slot:
            drafts[key] = v[arm]
    return use, drafts


def emit(rows):
    tables = summarize(rows)
    for items in tables.values():
        for r in items:
            for k in ("method", "control"):
                if k in r:
                    r[k] = SLOTS[r[k]]
    return tables


def draw(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    pred,
    blind,
    base,
    out,
    first,
    workers,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    layers, _ = load(fit, cfg, plain, relations, False)
    classifier = heads(relations, plain, cfg)
    meta, files = prior(base)
    pm = read(pred / "protocol.json")
    part = "first" if first else "all"
    pf = sealed(pred, part)
    verify(blind, BLIND)
    raw = read(blind / "prefix/paths.json")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or len(pf) != (8 if first else 500)
        or pm["small"]
        or len(raw) != 500
        or pm["helpers"] != helpers()
        or not meta["paired"] == cfg["paired"] == pm["paired"]
        or meta["fit"] != digest(fit / "done.json")
        or meta["mode"] != 1.1
    ):
        raise ValueError("Wrong blind inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "slots": SLOTS,
            "helpers": {
                **sources(),
                **signature(
                    ("draw_prefix_beam", "predict_part_aux", "predict_remaining_counts")
                ),
            },
            "pred": digest(pred / "protocol.json"),
            "blind": digest(blind / "done.json"),
            "base": digest(base / "all/done.json"),
            "fit": meta["fit"],
            "paired": cfg["paired"],
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / ("input_" + part + ".json"),
        {"source": stamp, "pred": digest(pred / part / "done.json")},
    )
    tasks = []
    for i in range(1, 9 if first else 501):
        f = out / f"case_{i:03d}.json"
        old = checked(base, files, i)
        plans = selected(checked(pred, pf, i), raw[i - 1])
        use, paths = owners(plans)
        drafts = {
            k: render_choice(
                net, x[i - 1 : i], classifier, layers["independent"], t, i, meta["mode"]
            )
            for k, t in paths.items()
        }
        replay = drafts.pop("prefix")
        if plans["original"] is not None:
            if replay["drawing"] != old["independent"]["drawing"] or any(
                replay["rules"][k] != old["rules"][k] for k in RULES
            ):
                raise ValueError("Invalid coordinate replay")
        elif old["independent"]["drawing"]["status"] == "ok":
            raise ValueError("Lost input")
        tasks.append(
            (
                f,
                {
                    "source": stamp,
                    "rank": i,
                    "old": files[f.name],
                    "use": use,
                    "pred": pf[f.name],
                },
                drafts,
            )
        )
    seals = batch_solve(tasks, workers)
    finish(out, part, seals)


def grade(paired, refs, drawings, topology, prefix, baseline, out, first, workers):
    part = "first" if first else "all"
    n = 8 if first else 500
    dm, df = inputs(drawings, part, "verify_part_aux")
    tm, tf = inputs(topology, part, "score_part_aux")
    pm, pf = inputs(prefix, "all", "audit_prefix_addresses")
    bm, bf = inputs(baseline, "all", "grade_receiver")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or dm["slots"] != SLOTS
        or dm["paired"] != digest(paired / "paired.json")
        or dm["pred"] != tm["pred"]
        or read(drawings / ("input_" + part + ".json"))["pred"]
        != read(topology / ("input_" + part + ".json"))["pred"]
        or pm["paired"] != dm["paired"]
        or dm["base"] != read(baseline / "input_all.json")["input"]
        or not tm["refs"] == bm["refs"] == digest(refs)
        or any(digest(Path("sewable/eval") / k) != v for k, v in bm["checks"].items())
    ):
        raise ValueError("Wrong grading inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "slots": SLOTS,
            "helpers": {
                **bm["helpers"],
                **signature(("grade_prefix_beam", "grade_port_stream")),
            },
            "input": digest(drawings / "protocol.json"),
            "prefix": digest(prefix / "all/done.json"),
            "top": digest(topology / "protocol.json"),
            "base": digest(baseline / "all/done.json"),
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / ("input_" + part + ".json"),
        {
            "source": stamp,
            "input": digest(drawings / part / "done.json"),
            "top": digest(topology / part / "done.json"),
        },
    )
    rows = []
    seals = {}
    tasks = []
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        f = out / f"case_{i:03d}.json"
        d = checked(drawings, df, i)
        b = checked(baseline, bf, i)
        t = checked(topology, tf, i)
        if b["input"] != d["old"] or b["unseen"] != t["unseen"]:
            raise ValueError("Wrong rank")
        prior_row = checked(prefix, pf, i)
        if t["input"] != d["pred"] or prior_row["unseen"] != t["unseen"]:
            raise ValueError("Different topology")
        top = {
            "prefix": {"exact": prior_row["prefix"]["exact"]},
            "sum": {"exact": t["plain"]["mean"]["exact"]},
            "mean": {"exact": t["both"]["mean"]["exact"]},
        }
        tasks.append(
            (
                ref,
                d,
                b,
                top,
                f,
                {
                    "source": stamp,
                    "rank": i,
                    "input": df[f.name],
                    "unseen": t["unseen"],
                },
            )
        )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (row, name, h) in enumerate(pool.map(grade_one, tasks), 1):
            rows.append(row)
            seals[name] = h
            if i % 50 == 0:
                print(i, flush=True)
    finish(out, part, seals, emit(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="stage", required=True)
    for stage, paths in (
        ("draw", "features data serial plain relations fit pred blind base out"),
        ("grade", "paired refs drawings topology prefix baseline out"),
    ):
        parser = sub.add_parser(stage)
        for key in paths.split():
            parser.add_argument(key, type=Path)
        parser.add_argument("--first", action="store_true")
        parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    args = vars(ap.parse_args())
    fn = {"draw": draw, "grade": grade}[args.pop("stage")]
    fn(**args)
