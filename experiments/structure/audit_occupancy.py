"""Fixed-cycle occupancy costs on independent development predictions only."""

import argparse
import json
from pathlib import Path

from audit_sewn_order import sewn
from paired8_transfer import load_sources
from paired_endpoint import DEVELOPMENT, locked
from predict_stitch_program import digest, read
from seam_fragments import signature
from select_by_draft import draft
from stitch_topology import contour_key, structure

from experiments.structure import connectivity_levels as level
from experiments.structure import occupancy_distance as distance

store = level.store
check = distance.check
SPEC = Path("docs/occupancy-distance.md")
STUDY = "occupancy_distance"
BASE = "boundary_energy_plans"
CROSS = "cross_generator"
ARCS = {
    BASE: "5d878c101f8c7cab746a31102ed467d59144d8a4bcd55612f57e21e3586ad776",
    level.STUDY: "ece63acef2507660a80b7493d72544a7ca1311b0a18a97ecd79efac685fd9bad",
    CROSS: "3374218b542a5ea34b3f2969b63bcb63eb150968e59809ea8de426b30fb0e828",
}
ARMS = ("geometry", "program", "joint")
GRADES = ("incidence", "oriented", "exact")
BINS = (
    "reject",
    "panels",
    "capacity",
    "sizes",
    "correct",
    "rewire",
    "two",
    "four",
    "more",
)
GROUPS = {"all": 500, "unseen": 111, "novel": 42, "external_new": 14}


def audit(source, target, prior, reg):
    if source is None:
        check(not any(prior[m] for m in GRADES))
        return {
            **dict.fromkeys(GRADES, 0),
            "witness": dict.fromkeys(GRADES[1:], "reject"),
        }
    score = level.compare(reg.keys(source), reg.keys(target))
    check(all(score[m] == prior[m] for m in GRADES))
    u, v = (distance.witness(source, target, b) for b in (False, True))
    if isinstance(u, dict):
        check(sewn((source[0], u["links"]), True) == sewn(target, True))
        check(not score["incidence"] or not u["cost"])
    else:
        check(u == v and not score["incidence"])
    if isinstance(v, dict):
        check(contour_key(source[0], v["links"]) == contour_key(*target))
        check(u["cost"] <= v["cost"])
        check(not score["exact"] or not v["cost"])
    else:
        check(not score["exact"])
    return {**{m: score[m] for m in GRADES}, "witness": {"oriented": u, "exact": v}}


def bucket(r, m):
    z = r["witness"][m]
    if isinstance(z, str):
        return z
    if z["cost"] == 0:
        return "correct" if r[m] else "rewire"
    return {2: "two", 4: "four"}.get(z["cost"], "more")


def measure(i, items, sig, src, reg):
    plans, history, other = items
    get, raw, cases, texts, refs = src
    _, g, q = get(i)
    check(
        history["input"][BASE] == sig[BASE]
        and all(other["input"][k] == v for k, v in q.items())
    )
    case, ref = cases[i - 1], refs[i - 1]
    check(
        case["rank"] == i
        and all(case[k] == ref[k] for k in ("images", "garment_id", "design_id"))
    )
    check(all(history[k] == other[k] for k in ("novel", "unseen")))
    target = structure(json.loads(ref["geometry_text"]))
    out = {}
    for k, method in (
        ("geometry", "geometry_procedure"),
        ("program", "program_emitted"),
    ):
        source = draft(texts[k][i - 1], k)
        z = g["results"][method]
        rr = raw[i, k]
        prev = other["scores"][k]
        check((source is None) == bool(z["generation_rejected"]))
        check(
            int(rr["complete"]) == z["complete"] == prev["complete"]
            and z["t2"] == prev["t2"]
        )
        out[k] = {
            **audit(source, target, prev, reg),
            "t2": int(rr["t2"]) if k == "geometry" else z["t2"],
            "procedure": g["results"][k + "_procedure"]["t2"],
            "complete": z["complete"],
        }
    base = plans["plans"]["joint"]
    out["joint"] = audit(
        level.named(base) if "actions" in base else None,
        target,
        history["results"]["joint"],
        reg,
    )
    grp = ("neither", "lost", "gained", "both")[
        out["geometry"]["t2"] + 2 * out["program"]["t2"]
    ]
    return {
        **{k: history[k] for k in GROUPS if k != "all"},
        "out": out,
        "contrast": grp,
        "source8": q,
    }


def tables(rows):
    totals = []
    contrasts = []
    for group, n in GROUPS.items():
        sub = [r for r in rows if group == "all" or r[group]]
        check(len(sub) == n)
        for cat in ("all", "neither", "lost", "gained", "both"):
            use = [r for r in sub if cat == "all" or r["contrast"] == cat]
            for k in ARMS:
                pop = [r["out"][k] for r in use]
                for m in GRADES[1:]:
                    bins = [bucket(v, m) for v in pop]
                    stats = {
                        "group": group,
                        "contrast": cat,
                        "arm": k,
                        "metric": m,
                        "n": len(pop),
                        **{b: bins.count(b) for b in BINS},
                    }
                    check(sum(stats[b] for b in BINS) == len(pop))
                    stats["graph"] = sum(r["incidence"] for r in pop)
                    for f in ("complete", "t2", "procedure"):
                        stats[f] = sum(r[f] for r in pop) if k != "joint" else -1
                    (totals if cat == "all" else contrasts).append(stats)
    return {"occupancy_distance.csv": totals, "occupancy_contrast.csv": contrasts}


def run(root, val, adr, refs, full, published):
    store.old.private(root)
    hashes, *src = load_sources(val, adr, refs)
    dev = locked(val / "graded.json", DEVELOPMENT)
    check(dev["scores"] == digest(val / "grade/scores.csv"))
    check(read(root / level.STUDY / "protocol.json")["refs"] == digest(refs))
    tag = {
        "code": digest(Path(__file__)),
        "refs": digest(refs),
        "spec": digest(SPEC),
        "archives": ARCS,
        "drawings": hashes,
        "validation": DEVELOPMENT,
        "modules": [
            digest(Path(v.__file__)) for v in (level, distance, store, level.iso)
        ],
        "helpers": signature(
            (
                "paired8_transfer",
                "paired_endpoint",
                "select_by_draft",
                "stitch_topology",
                "audit_sewn_order",
                "audit_ordered_instructions",
                "score_coupled_images",
                "project_stitch_addresses",
                "predict_stitch_program",
                "cross_generator_coverage",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    reg = level.Registry()
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: measure(i, items, sig, src, reg),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr", "refs"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
