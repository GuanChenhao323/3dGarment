"""Check if signed gains survive the independent geometry and execution tests."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import grade_physical_projection as outcome
from experiments.structure import grade_physical_ratios as signed

store = outcome.store
STUDY = "physical_ratio_transfer"
SIGNED = "299feb0a374318ab58bac14fb8465fe054e51feb7e24dfe4078ac75a44db5e65"
CONTROLS = ("classic", "shared", "snapped")
FIELDS = ("complete", "full_rule", "self_pass", "t2", "verified", "joint")
LABELS = ("neither", "loss", "gain", "both")


def label(a, b):
    return LABELS[2 * a + b]


def evaluate(i, items, sig):
    commands, geom, projection = items
    if (
        geom["input"][outcome.proj.STUDY] != sig[outcome.proj.STUDY]
        or commands["input"][signed.pred.STUDY]
        != projection["input"][signed.pred.STUDY]
        or any(geom[k] != commands[k] for k in ("group", "novel", "unseen"))
    ):
        raise ValueError("Unpaired scores")
    v = commands["scores"]["height"]
    scores = geom["scores"]
    z = {}
    for k in ("physical", *CONTROLS):
        a = scores[k]
        if (
            a["joint"] != a["full_rule"] * a["verified"] * a["self_pass"]
            or a["full_rule"] > a["complete"]
        ):
            raise ValueError("Inconsistent grade")
        z[k] = {"signed": v["pass"][k], **{m: a[m] for m in FIELDS}}
    return {"state": v["state"], "scores": z}


def tables(rows):
    if len(rows) != 500:
        raise ValueError("Population")
    table = []
    for k in CONTROLS:
        for t in LABELS:
            subset = [
                r
                for r in rows
                if label(r["scores"]["physical"]["signed"], r["scores"][k]["signed"])
                == t
            ]
            pairs = [(r["scores"]["physical"], r["scores"][k]) for r in subset]
            vals = {
                prefix + "_" + m: sum(p[j][m] for p in pairs)
                for j, prefix in enumerate(("physical", "control"))
                for m in FIELDS
            }
            flows = {
                "joint_" + l: sum(label(a["joint"], b["joint"]) == l for a, b in pairs)
                for l in LABELS
            }
            off = [r for r in subset if r["state"] == "unsupported"]
            table.append(
                {
                    "control": k,
                    "signed": t,
                    "n": len(pairs),
                    **vals,
                    **flows,
                    "off_grid": len(off),
                    "off_grid_joint": sum(
                        r["scores"]["physical"]["joint"] for r in off
                    ),
                }
            )
    return {"ratio_transfer.csv": table}


def run(root, archive, full, published):
    ref = read(root / signed.STUDY / "protocol.json")
    end = read(root / outcome.STUDY / "protocol.json")
    if (
        any(ref[k] != end[k] for k in ("paired", "refs"))
        or ref["code"] != digest(Path(signed.__file__))
        or end["code"] != digest(Path(outcome.__file__))
    ):
        raise ValueError("Study drift")
    tag = {
        "archives": {
            signed.STUDY: SIGNED,
            outcome.STUDY: archive,
            outcome.proj.STUDY: end["archives"][outcome.proj.STUDY],
        },
        "code": digest(Path(__file__)),
        "paired": ref["paired"],
        "refs": ref["refs"],
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("archive")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
