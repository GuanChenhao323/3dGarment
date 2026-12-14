"""Keep generated edge classes fixed and replace causal pointers with global matching."""

import argparse
import json
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from partition_planned_support import GROUPS
from predict_joint_assignment import infer, load
from predict_stitch_program import digest, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_prefix_beam import compare
from seam_fragments import signature
from stitch_topology import structure
from train_joint_assignment import MODES, strip
from train_planned_stitches import ARMS

HELPERS = (
    "predict_joint_assignment",
    "train_joint_assignment",
    "score_anonymous_beam",
    "score_prefix_beam",
    "draw_port_stream",
    "train_pair_readout",
    "score_coupled_images",
    "audit_sewn_order",
    "partition_planned_support",
    "stitch_topology",
    "train_planned_stitches",
)
KEYS = ("valid", "both", "incidence", "sewn_order", "oriented", "collapsed", "exact")


def seal(out, meta, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        dict(code=digest(Path(__file__)), helpers=signature(HELPERS), **meta),
    )
    pilot = None if first else inputs(out, "first", "reassign_planned_edges")[1]
    return digest(out / "protocol.json"), pilot


def apply(models, x, ids, seq):
    inp = [strip(seq[j][a]) for a in ARMS for j in range(len(ids))]
    rows = infer(models, x[[i - 1 for i in ids] * len(ARMS)], inp)
    byclass = {}
    result = []
    for j, i in enumerate(ids):
        v = {}
        for slot, a in enumerate(ARMS):
            raw = seq[j][a]
            z = rows[j + slot * len(ids)]
            k = (i, tuple(strip(raw)))
            if z != byclass.setdefault(k, z) or any(
                strip(t) != strip(raw) for t in z.values()
            ):
                raise ValueError("Assignment history leaked")
            v[a] = dict(original=raw, **z)
        result.append(v)
    return result


def batches(first, pilot, out, files, rows):
    for start in range(113, 121 if first else 501, 8):
        ids = list(range(start, min(start + 8, 501)))
        if pilot and start == 113:
            for i in ids:
                rows.append(checked(out, pilot, i))
                name = f"case_{i:03d}.json"
                files[name] = digest(out / name)
        else:
            yield ids


def blind(features, data, serial, plain, fit, decoded, out, first):
    nets, x, cfg = load(features, data, serial, plain, fit, False)
    dm, df = inputs(decoded, "all", "decode_planned_stitches")
    if dm["paired"] != cfg["paired"] or dm["small"]:
        raise ValueError("Study mismatch")
    stamp, pilot = seal(
        out,
        {
            "paired": cfg["paired"],
            "fit": digest(fit / "done.json"),
            "decoded": digest(decoded / "all/done.json"),
        },
        first,
    )
    files = {}
    for ids in batches(first, pilot, out, files, []):
        seq = [
            {
                a: b["actions"]
                for a, b in checked(decoded, df, i)["greedy"].items()
                if a in ARMS
            }
            for i in ids
        ]
        for i, v in zip(ids, apply(nets, x, ids, seq), strict=True):
            name = f"case_{i:03d}.json"
            record_json(
                out / name, {"rank": i, "source": stamp, "input": df[name], "result": v}
            )
            files[name] = digest(out / name)
    finish(out, "first" if first else "all", files)


def report(rows):
    table = []
    for tag in ("all", "unseen", *GROUPS):
        g = [r for r in rows if tag in r["tags"]]
        if not g:
            continue
        for stage in ("blind", "quota"):
            for a in ARMS:
                z = [r["results"][stage][a] for r in g]
                for m in ("original", *MODES):
                    totals = {k: sum(u[m][k] for u in z) for k in KEYS}
                    for k in ("incidence", "oriented", "exact"):
                        for kind, d in (("gain", 1), ("loss", -1)):
                            totals[k + "_" + kind] = sum(
                                u[m][k] - u["original"][k] == d for u in z
                            )
                    table.append(
                        dict(
                            support=tag,
                            stage=stage,
                            arm=a,
                            method=m,
                            n=len(g),
                            **totals,
                        )
                    )
    return table


def grade(features, data, serial, plain, fit, paired, refs, draw, reveal, out, first):
    nets, x, cfg = load(features, data, serial, plain, fit, False)
    bm, bf = inputs(draw, "all", "reassign_planned_edges")
    rm, rf = inputs(reveal, "all", "reveal_panel_budgets")
    if not (
        digest(paired / "paired.json") == cfg["paired"] == bm["paired"]
        and digest(fit / "done.json") == bm["fit"]
        and rm["sources"][0] == bm["decoded"]
    ):
        raise ValueError("Unrelated draws")
    cases = cohort(paired, refs)
    stamp, pilot = seal(
        out,
        {
            "refs": digest(refs),
            "draw": digest(draw / "all/done.json"),
            "reveal": digest(reveal / "all/done.json"),
        },
        first,
    )
    files = {}
    rows = []
    for ids in batches(first, pilot, out, files, rows):
        given = [checked(reveal, rf, i) for i in ids]
        seq = [{a: r["actions"][a]["quota"] for a in ARMS} for r in given]
        for i, r, v in zip(ids, given, apply(nets, x, ids, seq), strict=True):
            name = f"case_{i:03d}.json"
            obj = structure(json.loads(cases[i - 1]["geometry_text"]))
            cases_by_stage = {"blind": checked(draw, bf, i)["result"], "quota": v}
            stats = {}
            for stage, plans in cases_by_stage.items():
                stats[stage] = {}
                for a, z in plans.items():
                    vals = {m: compare(shape(t), obj) for m, t in z.items()}
                    if any(
                        vals["original"][k] != r["results"][a][stage][k] for k in KEYS
                    ):
                        raise ValueError("Original changed")
                    stats[stage][a] = vals
            row = {
                "rank": i,
                "source": stamp,
                "input": [bf[name], rf[name]],
                "tags": r["tags"],
                "quota": v,
                "results": stats,
            }
            record_json(out / name, row)
            files[name] = digest(out / name)
            rows.append(row)
    finish(out, "first" if first else "all", files, {"scores.csv": report(rows)})


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(required=True)
    for fn, paths in (
        (blind, ("decoded",)),
        (grade, ("paired", "refs", "draw", "reveal")),
    ):
        parser = sub.add_parser(fn.__name__)
        parser.set_defaults(fn=fn)
        for k in ("features", "data", "serial", "plain", "fit", *paths, "out"):
            parser.add_argument(k, type=Path)
        parser.add_argument("--first", action="store_true")
    opts = vars(ap.parse_args())
    opts.pop("fn")(**opts)
