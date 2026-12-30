"""Compare original geometric assignments with and without complete boundary recovery."""

import argparse
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import panel_rotation_transfer as rot

past = rot.previous
store = rot.store
STUDY = "boundary_transfer_strata"
SPEC = Path("docs/boundary-transfer-strata.md")
HISTORY = {
    past.STUDY: rot.HISTORY,
    **{k: past.ARCHIVES[k] for k in (past.scale.STUDY, past.prior.old.STUDY)},
}
ARMS = {"a": "aa", "m": "ma", "free": "free"}


def evaluate(items, sig):
    r, c, g, h = items
    if (
        r["input"][past.STUDY] != sig[past.STUDY]
        or any(c["input"][k] != sig[k] for k in list(HISTORY)[1:])
        or any(x["group"] != c["group"] for x in (r, g, h))
        or any(r[k] != g[k] or c[k] != g[k] for k in ("signed", "donor"))
        or c["full"] != g["scores"]["median"]["full"]
        or g["exact"] > g["signed"]
    ):
        raise ValueError("Inconsistent strata")
    out = {k: c[k] for k in ("signed", "group", "donor", "full", "unseen", "novel")}
    out.update(exact=g["exact"], panel_block=0, edge_block=0, rotated=0)
    for k, arm in ARMS.items():
        z = h["scores"][arm]["final"]
        out[k] = z["complete"]
        out[k + "_joint"] = z["joint"]
    if (
        out["a"] != c["fixed"]
        or out["a_joint"] != c["joint"]
        or out["m"] != c["mode_match"]
    ):
        raise ValueError("Transfer drift")
    if r["signed"]:
        ori = r["scores"]["original"]
        if out["a"] != ori["complete"]:
            raise ValueError("Rotation baseline mismatch")
        if not out["a"]:
            out["edge_block" if ori["panel"] else "panel_block"] = 1
        out["rotated"] = r["scores"]["fitted"]["complete"]
    return out


def within(rows, key):
    groups = defaultdict(lambda: [[], []])
    for r in rows:
        groups[r["group"]][r["exact"]].append(r[key])
    pairs = [(a, b) for a, b in groups.values() if a and b]
    shifts = [Fraction(sum(b), len(b)) - Fraction(sum(a), len(a)) for a, b in pairs]
    gap = sum(shifts, Fraction()) / max(1, len(pairs))
    return {
        "groups": len(pairs),
        "exact": sum(len(b) for _, b in pairs),
        "sewn": sum(len(a) for a, _ in pairs),
        "better": sum(s > 0 for s in shifts),
        "worse": sum(s < 0 for s in shifts),
        "gap_ppm": round(1000000 * gap),
        "advance": int(len(pairs) >= 10 and gap > Fraction(1, 10)),
    }


def summarize(group, boundary, seq):
    return {
        "group": group,
        "boundary": boundary,
        "n": len(seq),
        **{
            k: sum(r[k] for r in seq)
            for k in (
                "unseen",
                "novel",
                "a",
                "m",
                "free",
                "a_joint",
                "m_joint",
                "free_joint",
                "panel_block",
                "edge_block",
                "rotated",
            )
        },
        **{
            arm + "_" + label: sum(r[arm] - r["a"] == diff and r["signed"] for r in seq)
            for arm in ("m", "free", "rotated")
            for label, diff in (("gain", 1), ("loss", -1))
        },
    }


def tables(rows):
    groups = {
        "signed": [r for r in rows if r["signed"]],
        "role": [r for r in rows if r["signed"] and not r["donor"]],
        "full": [r for r in rows if r["full"]],
    }
    if (
        len(rows) != 500
        or sum(r["exact"] for r in rows) != 211
        or list(map(len, groups.values())) != [336, 119, 122]
    ):
        raise ValueError("Cohort drift")
    counts = [summarize("all", "unsigned", [r for r in rows if not r["signed"]])]
    strata = []
    for group, seq in groups.items():
        for value, name in enumerate(("sewn", "exact")):
            counts.append(
                summarize(group, name, [r for r in seq if r["exact"] == value])
            )
        for arm in ARMS:
            strata.append({"group": group, "arm": arm, **within(seq, arm)})
    return {"boundary_strata.csv": counts, "boundary_within.csv": strata}


def run(root, receipt, full, published):
    meta = read(root / rot.STUDY / "protocol.json")
    if meta["archives"] != rot.ARCHIVES or meta["code"] != digest(Path(rot.__file__)):
        raise ValueError("Geometry protocol drift")
    tag = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "archives": {rot.STUDY: receipt, **HISTORY},
        "modules": [digest(Path(k.__file__)) for k in (store, rot, past)],
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("receipt")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
