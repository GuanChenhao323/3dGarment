"""Certify reachability after bounded reweighting on the 13 recoverable misses."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import all_layout_rivals as solver
from experiments.structure import option_bounds as previous

pred, grade, closure, store, require = (
    previous.pred,
    previous.grade,
    previous.closure,
    previous.store,
    previous.require,
)
SPEC = Path("docs/all-layout-rivals.md")
STUDY = "all_layout_rivals"
ARCHIVES = {
    previous.STUDY: "081a05fb20aa3fccbd56c7710fc8002aad8af9efef9e6a5cbac0dc3e738f7a61",
    closure.STUDY: grade.COVER,
    pred.original.STUDY: pred.CONTROL,
}
RADII = (1, 2, 4)
STAGES = ("incidence", "oriented")


def evaluate(i, items, sig, pop, s, logits, train, near):
    before, menu, original = items
    require(
        before["input"][closure.STUDY] == sig[closure.STUDY]
        and before["input"][pred.original.STUDY] == sig[pred.original.STUDY]
    )
    if not before["eligible"] or before["hit"]:
        return {"miss": False}
    require(menu["miss"] and menu["near"]["ids"] == near[i - 1].tolist())
    target = grade.grade.old.structure(json.loads(pop[i - 1]["geometry_text"]))
    base = s.offsets[:-1] + original["plans"]["joint"]["picks"]
    keep = np.flatnonzero(pred.menu(s, base, train[near[i - 1]]))
    z = logits[1][i - 1].astype(float)
    out = {"miss": True, "external_new": menu["external_new"]}
    for stage in STAGES:
        allowed = menu["near"]["levels"][stage]["status"]
        require(allowed in ("found", "infeasible"))
        out[stage] = {}
        won = False
        for b in RADII:
            v = (
                solver.separate(s, z, keep, base, target, stage, b * np.log(2))
                if allowed == "found"
                else {"status": "structural", "rounds": []}
            )
            out[stage][str(b)] = v
            if v["status"] == "excluded":
                require(not won)
            if v["status"] == "strict":
                won = True
                if b == 1:
                    require(before["gaps"]["bounded"]["gap"] <= previous.TOL)
                if stage == "oriented":
                    require(out["incidence"][str(b)]["status"] != "excluded")
            if stage == "incidence" and b == 1:
                require(
                    bool(v["rounds"])
                    == (before["gaps"]["bounded"]["gap"] <= previous.TOL)
                )
    return out


def tables(rows):
    table = []
    for g in ("miss", "external_new"):
        sub = [r for r in rows if r["miss"] and r[g]]
        require(len(sub) == (13 if g == "miss" else 3))
        for stage in STAGES:
            for b in RADII:
                results = [r[stage][str(b)] for r in sub]
                status = [r["status"] for r in results]
                table.append(
                    {
                        "group": g,
                        "stage": stage,
                        "units": b,
                        "n": len(sub),
                        **{
                            k: status.count(k)
                            for k in ("structural", "strict", "excluded", "unknown")
                        },
                        "first": sum(
                            v["status"] == "excluded" and not v["rounds"]
                            for v in results
                        ),
                        "later": sum(
                            v["status"] == "excluded" and bool(v["rounds"])
                            for v in results
                        ),
                        "max_rounds": max(len(v["rounds"]) for v in results),
                        "total_rounds": sum(len(v["rounds"]) for v in results),
                    }
                )
    return {"all_layout_rivals.csv": table}


@torch.no_grad()
def run(
    features, data, serial, plain, paired, root, tower, cells, refs, full, published
):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta, s, _, logits, train, near, *_ = pred.prepare(
        features, data, serial, plain, paired, root, tower, cells
    )
    cfg = read(root / previous.STUDY / "protocol.json")
    require(
        meta == read(root / pred.STUDY / "protocol.json")
        and cfg["code"] == digest(Path(previous.__file__))
        and cfg["refs"] == digest(refs)
        and cfg["paired"] == meta["paired"]
    )
    tag = {
        "archives": ARCHIVES,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": meta["paired"],
        "refs": cfg["refs"],
        "modules": [
            digest(Path(mod.__file__))
            for mod in (
                pred,
                grade,
                closure,
                previous,
                solver,
                solver.cover,
                solver.cover.flow,
                store,
            )
        ],
    }
    pop = store.old.cohort(paired, refs)
    arc = {k: store.old.bind(root / k, v) for k, v in ARCHIVES.items()}
    pilot = {}

    def process(i, items, sig):
        v = evaluate(i, items, sig, pop, s, logits, train, near)
        if v["miss"]:
            key = str(i)
            stamp = hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()
            if key in pilot:
                require(pilot[key] == stamp)
            elif len(pilot) < 4:
                pilot[key] = stamp
        return v

    for i in range(1, 501):
        t = store.old.checked(root / previous.STUDY, arc[previous.STUDY], i)
        if t["eligible"] and not t["hit"]:
            process(
                i,
                [store.old.checked(root / k, v, i) for k, v in arc.items()],
                {k: v[f"case_{i:03d}.json"] for k, v in arc.items()},
            )
            if len(pilot) == 4:
                break
    require(len(pilot) == 4)
    tag["pilot"] = pilot
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (*pred.fit.height.ARGS, "refs"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
