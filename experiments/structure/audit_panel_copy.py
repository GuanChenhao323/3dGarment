"""Compare panel-profile availability with matched and displaced alternative drafts."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

from audit_sewn_order import sewn
from paired8_transfer import load_sources
from predict_stitch_program import digest, read
from seam_fragments import signature
from select_by_draft import draft
from stitch_topology import contour_key, structure

from experiments.structure import audit_occupancy as base
from experiments.structure import grade_occupancy as prior
from experiments.structure import panel_copy_limit as solver

check = solver.check
store = prior.store
SPEC = Path("docs/panel-copy-limit.md")
STUDY = "panel_copy_limit"
MODES = ("oriented", "sizes", "exact")
ARMS = ("geometry", "program")


def measure(source, target, other, shift, history):
    if source is None:
        check(history["witness"]["oriented"] == "reject")
        return {"count": "reject"}
    delta = len(source[0]) - len(target[0])
    count = "equal" if not delta else ("under" if delta < 0 else "over")
    check(bool(delta) == (history["witness"]["oriented"] == "panels"))
    data = {}
    for mode in MODES:
        banks = [
            solver.profile(x, mode).values() for x in (source, target, other, shift)
        ]
        r = solver.limits(*banks)
        check(r["extra"] - r["missing"] - r["copies"] == delta)
        if mode != "sizes":
            old = history["witness"][mode]
            check(
                (r["status"] == "same") == (isinstance(old, dict) and old["cost"] == 0)
            )
            if r["matched"]:
                w, origin = solver.construct(source, other, target, mode)
                unique = len({x for j, x in origin.values() if not j})
                check(
                    len(source[0]) - unique == r["extra"]
                    and sum(j for j, x in origin.values()) == r["missing"]
                )
                if mode == "oriented":
                    check(sewn(w, True) == sewn(target, True))
                else:
                    check(contour_key(*w) == contour_key(*target))
                r["witness"] = {"source": origin, "seams": w[1]}
        data[mode] = r
    for key in ("possible", "matched", "shift"):
        check(data["exact"][key] <= min(data[m][key] for m in MODES[:2]))
    return {"count": count, "modes": data}


def tables(rows):
    out = []
    for g, n in base.GROUPS.items():
        cohort = [r for r in rows if g == "all" or r[g]]
        check(len(cohort) == n)
        for arm in ARMS:
            pop = [r["result"][arm] for r in cohort]
            groups = {
                key: sum(r["count"] == key for r in pop)
                for key in ("equal", "reject", "under", "over")
            }
            check(sum(groups.values()) == n)
            for mode in MODES:
                valid = [r["modes"][mode] for r in pop if r["count"] != "reject"]
                sub = [r["modes"][mode] for r in pop if r["count"] in ("under", "over")]
                row = {
                    "group": g,
                    "arm": arm,
                    "mode": mode,
                    "n": n,
                    **groups,
                    "wrong": len(sub),
                    "already": sum(r["status"] == "same" for r in valid),
                }
                for k in ("copy", "delete", "both", "absent"):
                    row[k] = sum(r["status"] == k for r in sub)
                for k in ("copies", "extra", "missing", "possible", "matched", "shift"):
                    row[k] = sum(r[k] for r in sub)
                for k in (1, 2):
                    row["upto" + str(k)] = sum(
                        r["possible"] and r["copies"] + r["extra"] <= k for r in sub
                    )
                row["gain"] = sum(r["matched"] > r["shift"] for r in sub)
                row["loss"] = sum(r["matched"] < r["shift"] for r in sub)
                out.append(row)
    return {"panel_copy_limit.csv": out}


def run(root, val, adr, refs, full, published):
    store.old.private(root)
    cfg = read(root / base.STUDY / "protocol.json")
    hashes, get, _, cases, texts, refs_data = load_sources(val, adr, refs)
    check(
        cfg["drawings"] == hashes
        and cfg["refs"] == digest(refs)
        and cfg["code"] == digest(Path(base.__file__))
    )
    tag = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "archives": {base.STUDY: prior.SOURCE},
        "modules": [
            digest(Path(k.__file__))
            for k in (solver, store, prior, base, prior.pred.cost)
        ],
        "helpers": signature(
            (
                "paired8_transfer",
                "select_by_draft",
                "audit_sewn_order",
                "score_stitch_program",
                "stitch_topology",
                "paired_endpoint",
            )
        ),
        "refs": digest(refs),
        "validation": cfg["validation"],
    }

    @lru_cache(None)
    def shape(k, i):
        return draft(texts[k][i], k)

    def calculate(i, items, sig):
        (old,) = items
        _, _, q = get(i)
        j = i - 1
        check(
            q == old["source8"] and cases[j]["design_id"] == refs_data[j]["design_id"]
        )
        target = structure(json.loads(refs_data[j]["geometry_text"]))
        result = {
            k: measure(
                shape(k, j),
                target,
                shape(h, j),
                shape(h, (j + 250) % 500),
                old["out"][k],
            )
            for k, h in (ARMS, ARMS[::-1])
        }
        return {**{k: old[k] for k in base.GROUPS if k != "all"}, "result": result}

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, calculate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr", "refs"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
