"""Apply the same frozen single-selection and beam metrics to action-family training."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_prefix_addresses import capacity
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_live_address import FIELDS, choice, cohorts, score
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval


def report(rows):
    table, tests = [], []
    for tag, g in cohorts(rows):
        for policy in ("mean", "any"):
            for m in ("plain", "family"):
                table.append(
                    {
                        "n": len(g),
                        "support": tag,
                        "method": m,
                        "policy": policy,
                        "paths": sum(r[m]["paths"] for r in g),
                        "same": sum(1 if m == "plain" else r["same"] for r in g),
                        **{k: sum(r[m][policy][k] for r in g) for k in FIELDS},
                    }
                )
            if len(rows) != 500:
                continue
            keys = (
                "valid",
                "stitches",
                "both",
                "degrees",
                "incidence",
                "oriented",
                "exact",
            )
            d = np.array(
                [
                    [x["family"][policy][k] - x["plain"][policy][k] for k in keys]
                    for x in g
                ],
                float,
            )
            for k, col, ci in zip(keys, d.T, interval(d), strict=True):
                tests.append(
                    {**effect(tag, "family", "plain", k, col, ci), "policy": policy}
                )
    return {"summary.csv": table, **({"pairs.csv": tests} if tests else {})}


def run(paired, refs, fit, old, control, out, first):
    part = "first" if first else "all"
    fm, ff = inputs(fit, part, "train_action_family")
    gm, gf = inputs(old, "all", "score_live_address")
    cm, cf = inputs(control, "all", "predict_live_address")
    done = read(fit / "done.json")
    proof = read(fit / "family.json")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or fm["small"]
        or gm["refs"] != digest(refs)
        or done["source"] != digest(fit / "protocol.json")
        or done["files"]["family"] != digest(fit / "family.json")
        or proof["weights"] != digest(fit / "family.pt")
        or len(proof["history"]) != len(fm["orders"])
        or proof["source"] != done["source"]
        or gm["pred"] != digest(control / "protocol.json")
        or not fm["paired"] == cm["paired"] == digest(paired / "paired.json")
    ):
        raise ValueError("Wrong archives")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **gm["helpers"],
                **fm["helpers"],
                **signature(("score_live_address", "train_action_family")),
            },
            "fit": digest(fit / "done.json"),
            "old": digest(old / "all/done.json"),
            "control": digest(control / "all/done.json"),
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / f"input_{part}.json",
        {"source": stamp, "input": digest(fit / part / "done.json")},
    )
    n = 8 if first else 500
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        f = out / f"case_{i:03d}.json"
        prev = checked(old, gf, i)
        x = checked(fit, ff, i)
        orig = checked(control, cf, i)
        if prev["input"] != cf[f.name] or x["fit"] != digest(fit / "done.json"):
            raise ValueError("Unpaired")
        target = structure(json.loads(ref["geometry_text"]))
        family = score(x, target, capacity(target), {})
        row = {
            "rank": i,
            "source": stamp,
            "input": ff[f.name],
            "base": gf[f.name],
            **{k: prev[k] for k in ("unseen", "population", "novel", "plain")},
            "family": family,
            "same": int(choice(orig["plain"]) == choice(x)),
        }
        record_json(f, row)
        files[f.name] = digest(f)
        rows.append(row)
    if len(files) != n:
        raise ValueError("Missing cases")
    finish(out, part, files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "fit", "old", "control", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
