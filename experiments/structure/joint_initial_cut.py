"""Pre-projection raw cut safeguard and matched replay on Joint layouts."""

import argparse
from pathlib import Path

from guard_cut_geometry import failures
from predict_stitch_program import digest, read
from score_stitch_program import parse_output
from seam_fragments import signature

from experiments.structure import grade_joint_conditions as prior
from sewable.gen.stitch_program import compact

store = prior.store
SPEC = Path("docs/joint-initial-cut.md")
CHOICE = "joint_cut_choice"
GRADE = "joint_cut_grade"
DRAW = prior.draw.STUDY
RAW = "boundary_geometry"
ARMS = {"ga": "aa", "gm": "ma"}
PAIRS = (("ga", "gm"), ("ga", "aa"), ("gm", "ma"), ("ga", "free"), ("gm", "free"))
PRED = {
    DRAW: "457704a57b6126a61ff4b6a484aabac05c933ad8ecd9ddaa97042c6aa2f66901",
    RAW: prior.draw.ARCHIVES[RAW],
}
SCORES = "e4f3fa5fbf7a2e5e63d88b0c294e96524567983bb18e84f693a29ce9c3455956"


def choose(i, items, sig):
    row, free = items
    if row["input"][RAW] != sig[RAW]:
        raise ValueError("Different Free generation")
    selected = {}
    for policy, k in ARMS.items():
        item = row["entries"]["a" if row["same"] else k[0]]
        selected[policy] = k
        if item["drawing"]["status"] != "ok":
            continue
        obj = item["drawing"]["geometry"]
        if (
            obj["stitches"] != free["drawing"]["geometry"]["stitches"]
            or item["rules"]["a"] != free["rules"]["aligned"]
        ):
            raise ValueError("Changed commands or partners")
        if failures(parse_output(compact(obj), "geometry")[0]):
            selected[policy] = "free"
    return {"selected": selected}


def grade(i, items, sig):
    choice, row = items
    if any(choice["input"][k] != row["input"][k] for k in PRED):
        raise ValueError("Different predictions")
    scores = {k: row["scores"][k]["final"] for k in ("aa", "ma", "free")}
    switches = {}
    for policy, k in ARMS.items():
        raw = row["scores"][k]["raw"]
        change = int(raw["valid"] and raw["t1_fail"])
        owner = choice["selected"][policy]
        if owner != ("free" if change else k):
            raise ValueError("Unexpected fallback")
        scores[policy] = scores[owner]
        switches[k] = change
    return {
        **{k: row[k] for k in ("group", "unseen", "novel")},
        "scores": scores,
        "switches": switches,
    }


def tables(rows):
    stats = []
    pairs = []
    cuts = []
    for group, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        sub = [r for r in rows if group == "all" or r[group]]
        if len(sub) != n:
            raise ValueError("Population drift")
        for k in ("ga", "gm", "aa", "ma", "free"):
            z = {m: sum(r["scores"][k][m] for r in sub) for m in prior.METRICS}
            stats.append({"group": group, "arm": k, "n": n, **z})
        union = sum(
            any(r["scores"][k]["joint"] for k in ("aa", "ma", "free")) for r in sub
        )
        for k in ARMS.values():
            x = [(r["switches"][k], r["scores"][k]["t1_fail"]) for r in sub]
            cuts.append(
                {
                    "group": group,
                    "arm": k,
                    "n": n,
                    "fallbacks": sum(a for a, b in x),
                    "persistent": x.count((1, 1)),
                    "removed": x.count((1, 0)),
                    "introduced": x.count((0, 1)),
                    "clean": x.count((0, 0)),
                    "union": union,
                }
            )
        metrics = ("joint", "verified", "t2", "t1_fail", "iou_ppm", "f1_ppm")
        for a, b in PAIRS:
            diff = [
                [r["scores"][a][m] - r["scores"][b][m] for m in metrics] for r in sub
            ]
            pairs.extend(
                {"group": group, "arm": a, "control": b, **d}
                for d in prior.prior.comparison.paired(sub, metrics, diff)
            )
    return {
        "joint_cut_totals.csv": stats,
        "joint_cut_pairs.csv": pairs,
        "joint_cut_origins.csv": cuts,
    }


def run(root, receipt, full, published):
    name = GRADE if receipt else CHOICE
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": PRED,
        "modules": [
            digest(Path(m.__file__)) for m in (prior, store, prior.prior.comparison)
        ],
        "helpers": signature(("guard_cut_geometry", "score_stitch_program")),
    }
    if full:
        store.old.base.check(root / name, "first")
    if not receipt:
        store.stage(root, name, tag, full, published, choose)
        return
    if read(root / CHOICE / "protocol.json") != tag:
        raise ValueError("Selection protocol drift")
    tag["archives"] = {CHOICE: receipt, prior.STUDY: SCORES}
    store.stage(root, name, tag, full, published, grade, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--receipt")
    for key in ("full", "published"):
        p.add_argument("--" + key, action="store_true")
    run(**vars(p.parse_args()))
