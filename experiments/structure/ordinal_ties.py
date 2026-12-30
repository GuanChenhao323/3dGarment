"""Resolve tied costs on image-only plans, then separately join sealed grades."""

import argparse
import math
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import boundary_program_order as orders
from experiments.structure import ordinal_preference as audit

store = orders.store
STUDY = "ordinal_ties"
GRADE = "ordinal_tie_grade"
ORDER = "1a348590fb86f0d3e191f7cc84ea9c7117eceac9b101b52fba10f832d4e7c111"
SOURCES = {audit.prior.STUDY: audit.pred.CONTROL, audit.pred.STUDY: audit.PLANS}
METRICS = ("incidence", "oriented", "exact", "named", "sewn_full", "exact_full")


def choose(height, rank):
    for p in (height, rank):
        if p.get("actions"):
            if not math.isfinite(p["regret"]) or p["regret"] < 0:
                raise ValueError("Bad regret")
        elif "failure" not in p:
            raise ValueError("Unrecorded rejection")
    if not height.get("actions") or not rank.get("actions"):
        first = "height" if height.get("actions") else "rank"
        return {"tied": first, "best": first, "status": "reject"}
    delta = height["regret"] - rank["regret"]
    tie = abs(delta) <= 1e-5
    return {
        "tied": "height" if tie else "rank",
        "best": "height" if tie or delta < 0 else "rank",
        "status": "equal" if tie else "height" if delta < 0 else "rank",
    }


def predict(i, items, sig):
    h, r = items
    if r["input"][audit.prior.STUDY] != sig[audit.prior.STUDY]:
        raise ValueError("Mismatched sources")
    return {"choice": choose(h["plans"]["height"], r["plans"]["rank"])}


def evaluate(i, items, sig):
    h, r, choice, grade, order = items
    if (
        choice["input"] != {k: sig[k] for k in SOURCES}
        or choice["choice"] != predict(i, (h, r), sig)["choice"]
        or any(
            grade["input"][k] != sig[k] or order["input"][k] != sig[k] for k in SOURCES
        )
        or order["input"][audit.grade.STUDY] != sig[audit.grade.STUDY]
        or order["novel"] != grade["novel"]
    ):
        raise ValueError("Selection or archive drift")
    values = {}
    for k in ("height", "rank"):
        z = grade["outputs"][k]
        s = order["outputs"][k]["operations"]
        if bool(z["exact"]) != bool(s["exact"]) or bool(z["oriented"]) != bool(
            s["sewn"]
        ):
            raise ValueError("Changed match")
        values[k] = {
            **{m: z[m] for m in METRICS[:4]},
            "sewn_full": int(s["sewn"] == 4),
            "exact_full": int(s["exact"] == 4),
        }
    return {"novel": grade["novel"], "choice": choice["choice"], "values": values}


def tables(rows):
    totals = []
    pairs = []
    for group, n in (("all", 500), ("novel", 42)):
        seq = [r for r in rows if group == "all" or r["novel"]]
        if len(seq) != n:
            raise ValueError("Cohort drift")
        for k in ("tied", "best"):
            meta = {"group": group, "arm": k, "n": n}
            chosen = [r["values"][r["choice"][k]] for r in seq]
            totals.append(
                {
                    **meta,
                    "ties": sum(r["choice"]["status"] == "equal" for r in seq),
                    "use_height": sum(r["choice"][k] == "height" for r in seq),
                    **{m: sum(z[m] for z in chosen) for m in METRICS},
                }
            )
            for base in ("height", "rank"):
                for m in METRICS:
                    diffs = [
                        c[m] - r["values"][base][m]
                        for r, c in zip(seq, chosen, strict=True)
                    ]
                    pairs.append(
                        {
                            **meta,
                            "control": base,
                            "metric": m,
                            "gain": diffs.count(1),
                            "loss": diffs.count(-1),
                        }
                    )
    return {"ordinal_ties.csv": totals, "ordinal_tie_pairs.csv": pairs}


def run(root, archive, full, published):
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(Path("docs/ordinal-ties.md")),
        "archives": dict(SOURCES),
        "store": digest(Path(store.__file__)),
    }
    name = STUDY
    if archive:
        src = root / STUDY
        if (
            digest(src / "all/done.json") != archive
            or read(src / "protocol.json") != tag
        ):
            raise ValueError("Choices must be sealed")
        name = GRADE
        tag["archives"].update(
            {STUDY: archive, audit.grade.STUDY: audit.SCORES, orders.STUDY: ORDER}
        )
    if full:
        store.old.base.check(root / name, "first")
    store.stage(
        root,
        name,
        tag,
        full,
        published,
        evaluate if archive else predict,
        tables if archive else None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--archive")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
