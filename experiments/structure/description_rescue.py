"""Match archived optional text interventions to newer single-view failures."""

import argparse
import json
from pathlib import Path

from grade_conditional_links import tally
from predict_stitch_program import digest, read
from seam_fragments import signature
from stitch_topology import structure

from experiments.structure import inventory_views as prior

store = prior.store
STUDY = "description_rescue"
SPEC = Path("docs/description-rescue.md")
ARCHIVES = {
    **prior.ARCHIVES,
    "silent_grade": "a573520604106a3c6361e5b9b5591b5f320e5ff3809e4ba1056d1a90f1117469",
    "silent_plans": "ab5f238be27f2d3529bfbc172c938385d4faafc0042fd15cc6ff5f28814b5ab0",
}
FIELDS = ("incidence", "oriented", "exact")
ARMS = ("current", "joint", "silent", "caption", "shift")


def evaluate(items, sig, ref):
    cur, gap, old, src = items
    z = prior.evaluate((cur, gap), "unused")
    tag = "novel" if cur["novel"] else "boundary" if cur["unseen"] else "familiar"
    if (
        old["input"][0] != sig["silent_plans"]
        or old["available"] != src["available"]
        or old["tag"] != tag
        or old["group"] != cur["group"]
    ):
        raise ValueError("Wrong stratum or case")
    target = structure(json.loads(ref["geometry_text"]))
    scores = {"current": {k: cur["results"]["joint"][k] for k in FIELDS}}
    for arm in ARMS[1:]:
        r = tally(src["plans"][arm], target, src["plans"]["joint"]["actions"])
        if any(r[k] != v for k, v in old["scores"][arm].items()):
            raise ValueError("Historical grade changed")
        scores[arm] = {k: r[k] for k in FIELDS}
    if not old["available"] and any(
        src["plans"][k] != src["plans"]["silent"] for k in ("caption", "shift")
    ):
        raise ValueError("Changed without text")
    return {
        **{k: cur[k] for k in ("missing", "unseen", "novel", "novel_missing")},
        "counts": z["counts_first"],
        "available": old["available"],
        "silent_both": old["scores"]["silent"]["both"],
        "scores": scores,
    }


def tables(rows):
    rec = []
    for g in ("all", "missing", "counts", "unseen", "novel", "novel_missing"):
        for subset in ("all", "described"):
            sub = [
                r
                for r in rows
                if (g == "all" or r[g]) and (subset == "all" or r["available"])
            ]
            for arm in ARMS:
                t = {"group": g, "subset": subset, "arm": arm, "n": len(sub)}
                for k in FIELDS:
                    diff = [r["scores"][arm][k] - r["scores"]["silent"][k] for r in sub]
                    t[k] = sum(r["scores"][arm][k] for r in sub)
                    t[k + "_gain"] = diff.count(1)
                    t[k + "_loss"] = diff.count(-1)
                    if k == "incidence":
                        t["gain_after_totals"] = sum(
                            d == 1 and bool(r["silent_both"])
                            for r, d in zip(sub, diff, strict=True)
                        )
                rec.append(t)
    index = {(r["group"], r["arm"]): r for r in rec if r["subset"] == "all"}
    a = index["missing", "caption"]
    n = index["novel_missing", "caption"]
    if [
        index[k, "current"]["n"]
        for k in ("all", "missing", "counts", "unseen", "novel", "novel_missing")
    ] != [500, 116, 103, 111, 42, 30]:
        raise ValueError("Wrong group sizes")
    gate = {
        "gain": int(a["incidence_gain"] - a["incidence_loss"] >= 5),
        "shift": int(a["incidence"] > index["missing", "shift"]["incidence"]),
        "novel": int(n["oriented_gain"] > n["oriented_loss"]),
    }
    return {
        "description_rescue.csv": rec,
        "description_rescue_gate.csv": [{**gate, "train": int(all(gate.values()))}],
    }


def run(root, paired, refs, full, published):
    cfg = {k: read(root / k / "protocol.json") for k in ARCHIVES}
    if (
        any(
            cfg[k]["paired"] != digest(paired / "paired.json")
            for k in ARCHIVES
            if k != "silent_grade"
        )
        or any(
            cfg[k]["refs"] != digest(refs)
            for k in (prior.current.STUDY, "silent_grade")
        )
        or cfg["silent_grade"]["plans"] != ARCHIVES["silent_plans"]
    ):
        raise ValueError("Population mismatch")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "paired": digest(paired / "paired.json"),
        "refs": digest(refs),
        "modules": [digest(Path(m.__file__)) for m in (prior, store)],
        "helpers": signature(
            ("grade_conditional_links", "stitch_topology", "score_coupled_images")
        ),
    }
    pop = store.old.cohort(paired, refs)
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
